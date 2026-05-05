from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.transfuser_dino.transfuser_dino_backbone import TransfuserDinoBackbone
from navsim.agents.transfuser_dino.transfuser_dino_config import TransfuserDinoConfig
from navsim.agents.transfuser.transfuser_features import BoundingBox2DIndex
from navsim.common.enums import StateSE2Index
from navsim.agents.utils.layers.mlp import DeepDinoProjector

def tokens_to_map(x: torch.Tensor, H: int, W: int, patch_size: int = 16) -> torch.Tensor:
    """
    x: [B, T, C] 
    return: [B, C, gh, gw]
    """
    B = x.shape[0]
    gh, gw = H // patch_size, W // patch_size
    patch = x.transpose(1, 2).contiguous().view(B, -1, gh, gw)
    return patch
    
def map_to_tokens(x: torch.Tensor) -> torch.Tensor:
    """
    x: [B, C, gh, gw]
    return: [B, T, C]
    """
    B, C = x.shape[0], x.shape[1]
    token = x.view(B, C, -1).transpose(1, 2).contiguous()
    return token

class TransfuserDinoModel(nn.Module):
    """Torch module for Transfuser-DINO."""

    def __init__(self, trajectory_sampling: TrajectorySampling, config: TransfuserDinoConfig):
        """
        Initializes TransFuser-DINO torch module.
        :param trajectory_sampling: trajectory sampling specification.
        :param config: global config dataclass of TransFuser-DINO.
        """

        super().__init__()

        if config.detect_boxes:
            self._query_splits = [1, config.num_bounding_boxes]
        else:
            self._query_splits = [1]
            

        self._config = config
        self._backbone = TransfuserDinoBackbone(config)

        # self._keyval_embedding = nn.Embedding(8**2 + 1, config.tf_d_model)  # 8x8 feature grid + trajectory
        self._query_embedding = nn.Embedding(sum(self._query_splits), config.tf_d_model)

        # Project DINO features to tf_d_model
        self._dino_proj = nn.Sequential(
            nn.Linear(config.dino_embed_dim, config.tf_d_model * 2),
            nn.LayerNorm(config.tf_d_model * 2),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.tf_d_model * 2, config.tf_d_model * 2),
            nn.LayerNorm(config.tf_d_model * 2),
            nn.LeakyReLU(),
            nn.Dropout(0.1),
            nn.Linear(config.tf_d_model * 2, config.tf_d_model * 2),
            nn.LayerNorm(config.tf_d_model * 2),
            nn.LeakyReLU(),
            nn.Linear(config.tf_d_model * 2, config.tf_d_model),
        )

        if config.use_cnn:
            self.dino_up_sampling_conv = nn.Sequential(
                nn.Conv2d(in_channels=config.tf_d_model, out_channels=config.tf_d_model * 4, kernel_size=3, padding=1, bias=False),
                nn.PixelShuffle(upscale_factor=2),
                nn.BatchNorm2d(num_features=config.tf_d_model),
                nn.LeakyReLU(inplace=True),
                nn.Conv2d(config.tf_d_model, config.tf_d_model, kernel_size=(3, 3), stride=1, padding=(1, 1), bias=False),
                nn.BatchNorm2d(num_features=config.tf_d_model),
                nn.LeakyReLU(inplace=True),
            )
            
            self.dino_down_sampling_conv = nn.Sequential(
                nn.Conv2d(in_channels=config.tf_d_model, out_channels=config.tf_d_model, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(num_features=config.tf_d_model),
                nn.LeakyReLU(inplace=True),
                nn.Conv2d(in_channels=config.tf_d_model, out_channels=config.tf_d_model, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(num_features=config.tf_d_model),
                nn.LeakyReLU(inplace=True),
            )
        
        if config.use_qformer:
            self._keyval_embedding = nn.Embedding(config.dino_token_num + sum(self._query_splits) + 1, config.tf_d_model)  #dino_token_num+query_embedding+status_embedding
        else:
            self._keyval_embedding = nn.Embedding(config.dino_token_num, config.tf_d_model)
        
        self._status_encoding = nn.Linear(4 + 2 + 2, config.tf_d_model)

        tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )

        self._tf_decoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)

        if config.detect_boxes:
            self._agent_head = AgentHead(
                num_agents=config.num_bounding_boxes,
                d_ffn=config.tf_d_ffn,
                d_model=config.tf_d_model,
            )

        self._trajectory_head = TrajectoryHead(
            num_poses=trajectory_sampling.num_poses,
            d_ffn=config.tf_d_ffn,
            d_model=config.tf_d_model,
        )

        self._bev_semantic_head = nn.Sequential(
            nn.Conv2d(
                config.tf_d_model,
                config.bev_features_channels,
                kernel_size=(3, 3),
                stride=1,
                padding=(1, 1),
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                config.bev_features_channels,
                config.num_bev_classes,
                kernel_size=(1, 1),
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Upsample(
                size=(config.lidar_resolution_height // 2, config.lidar_resolution_width),
                mode="bilinear",
                align_corners=False,
            ),
        )

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        dino_feature = features.get("dino_feature")
        status_feature: torch.Tensor = features["status"]
        
        batch_size = status_feature.shape[0]
        
        if dino_feature is None and self._config.load_dino:
            image = features["image"]
            if self._config.freeze_dino:
                with torch.no_grad():
                    dino_output = self._backbone(image)
            else:
                dino_output = self._backbone(image)
            cls_token = dino_output['x_norm_clstoken'].unsqueeze(1)
            storage_tokens = dino_output['x_storage_tokens']
            patch_tokens = dino_output['x_norm_patchtokens']
            dino_feature = torch.cat([cls_token, storage_tokens, patch_tokens], dim=1)

        dino_feature = self._dino_proj(dino_feature)  # [B, N, tf_d_model]
        
        dino_cls, dino_patch = torch.split(dino_feature, [5, self._config.dino_token_num - 5], dim=1)
        # patch_tokens = dino_feature[:, 5:, :].view(batch_size, self._config.patch_height, self._config.patch_width, self._config.tf_d_model).contiguous()
        patch_tokens = tokens_to_map(dino_patch, self._config.camera_height, self._config.camera_width)

        if self._config.use_cnn:
            patch_tokens = self.dino_up_sampling_conv(patch_tokens)
            dino_feature = self.dino_down_sampling_conv(patch_tokens)
            dino_feature = map_to_tokens(dino_feature)
            dino_feature = torch.cat([dino_cls, dino_feature], dim=1)
        
        # bev_semantic_map = self._bev_semantic_head(patch_tokens.permute(0, 3, 1, 2).contiguous())
        bev_semantic_map = self._bev_semantic_head(patch_tokens)
        
        status_encoding = self._status_encoding(status_feature).unsqueeze(1)  #[b, 1, d_model]
        
        if self._config.use_qformer:
            keyval = torch.cat([dino_feature, status_encoding, self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)], dim=1)  #[b, obs_len+1, d_model]        
            query = keyval
        else:
            query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
            # concat status into query
            # keyval = dino_feature
            keyval = dino_feature + status_encoding #[b, obs_len+1, d_model]

        keyval = keyval + self._keyval_embedding.weight[None, ...]

        query_out = self._tf_decoder(query, keyval)
        
        output: Dict[str, torch.Tensor] = {}

        if self._config.use_qformer:
            dino_query, status_query, trajectory_query, agents_query = query_out.split([self._config.dino_token_num,1, 1, self._config.num_bounding_boxes], dim=1)
        elif self._config.detect_boxes:
            trajectory_query, agents_query = query_out.split(self._query_splits, dim=1)
            agents = self._agent_head(agents_query)
            output.update(agents)
        else:
            trajectory_query = query_out

        # trajectory_query = trajectory_query + status_encoding
        trajectory = self._trajectory_head(trajectory_query)
        output.update(trajectory)

        output.update({"bev_semantic_map": bev_semantic_map})

        return output


class AgentHead(nn.Module):
    """Bounding box prediction head."""

    def __init__(
        self,
        num_agents: int,
        d_ffn: int,
        d_model: int,
    ):
        """
        Initializes prediction head.
        :param num_agents: maximum number of agents to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(AgentHead, self).__init__()

        self._num_objects = num_agents
        self._d_model = d_model
        self._d_ffn = d_ffn

        self._mlp_states = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, BoundingBox2DIndex.size()),
        )

        self._mlp_label = nn.Sequential(
            nn.Linear(self._d_model, 1),
        )

    def forward(self, agent_queries) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""

        agent_states = self._mlp_states(agent_queries)
        agent_states[..., BoundingBox2DIndex.POINT] = agent_states[..., BoundingBox2DIndex.POINT].tanh() * 32
        agent_states[..., BoundingBox2DIndex.HEADING] = agent_states[..., BoundingBox2DIndex.HEADING].tanh() * np.pi

        agent_labels = self._mlp_label(agent_queries).squeeze(dim=-1)

        return {"agent_states": agent_states, "agent_labels": agent_labels}


class TrajectoryHead(nn.Module):
    """Trajectory prediction head."""

    def __init__(self, num_poses: int, d_ffn: int, d_model: int):
        """
        Initializes trajectory head.
        :param num_poses: number of (x,y,θ) poses to predict
        :param d_ffn: dimensionality of feed-forward network
        :param d_model: input dimensionality
        """
        super(TrajectoryHead, self).__init__()

        self._num_poses = num_poses
        self._d_model = d_model
        self._d_ffn = d_ffn

        self._mlp = nn.Sequential(
            nn.Linear(self._d_model, self._d_ffn),
            nn.ReLU(),
            nn.Linear(self._d_ffn, num_poses * StateSE2Index.size()),
        )

    def forward(self, object_queries) -> Dict[str, torch.Tensor]:
        """Torch module forward pass."""
        poses = self._mlp(object_queries).reshape(-1, self._num_poses, StateSE2Index.size())
        poses[..., StateSE2Index.HEADING] = poses[..., StateSE2Index.HEADING].tanh() * np.pi
        return {"trajectory": poses}

