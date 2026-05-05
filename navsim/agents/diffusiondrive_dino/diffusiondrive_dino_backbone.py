from typing import Tuple, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel

from navsim.agents.diffusiondrive_dino.diffusiondrive_dino_config import DiffusionDriveDinoConfig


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


class DiffusionDriveDinoBackbone(nn.Module):

    def __init__(self, config: DiffusionDriveDinoConfig):
        super().__init__()
        self.config = config
        self._load_method = getattr(config, 'dino_load_method', 'torch_hub')

        self._dino_backbone: Optional[nn.Module] = None
        if config.load_dino:
            self._dino_backbone = self._load_dino_backbone()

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
                nn.Conv2d(
                    in_channels=config.tf_d_model,
                    out_channels=config.tf_d_model * 4,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.PixelShuffle(upscale_factor=2),
                nn.BatchNorm2d(num_features=config.tf_d_model),
                nn.LeakyReLU(inplace=True),
                nn.Conv2d(
                    config.tf_d_model,
                    config.tf_d_model,
                    kernel_size=(3, 3),
                    stride=1,
                    padding=(1, 1),
                    bias=False,
                ),
                nn.BatchNorm2d(num_features=config.tf_d_model),
                nn.LeakyReLU(inplace=True),
            )

            self.dino_down_sampling_conv = nn.Sequential(
                nn.Conv2d(
                    in_channels=config.tf_d_model,
                    out_channels=config.tf_d_model,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(num_features=config.tf_d_model),
                nn.LeakyReLU(inplace=True),
                nn.Conv2d(
                    in_channels=config.tf_d_model,
                    out_channels=config.tf_d_model,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(num_features=config.tf_d_model),
                nn.LeakyReLU(inplace=True),
            )

    def _load_dino_backbone(self) -> nn.Module:
        """Load DINO backbone from torch hub or transformers."""
        if self._load_method == "torch_hub":
            return self._load_dino_from_torch_hub()
        elif self._load_method == "transformers":
            return self._load_dino_from_transformers()
        else:
            raise ValueError(
                f"Unsupported dino_load_method: {self._load_method}. "
                "Must be 'torch_hub' or 'transformers'"
            )

    def _load_dino_from_torch_hub(self) -> nn.Module:
        """Load DINO backbone from local torch hub."""
        dino_model = torch.hub.load(
            self.config.dino_repo_path,
            self.config.dino_model,
            source="local",
            weights=self.config.dino_weights_path,
        )
        if getattr(self.config, 'freeze_dino', True):
            dino_model.eval()
            for param in dino_model.parameters():
                param.requires_grad = False
        return dino_model

    def _load_dino_from_transformers(self) -> nn.Module:
        """Load DINO backbone from transformers AutoModel."""
        dino_model = AutoModel.from_pretrained(self.config.dino_transformers_path)
        if getattr(self.config, 'freeze_dino', True):
            dino_model.eval()
            for param in dino_model.parameters():
                param.requires_grad = False
        else:
            if hasattr(dino_model, 'embeddings'):
                if hasattr(dino_model.embeddings, 'mask_token'):
                    dino_model.embeddings.mask_token.requires_grad = False
        return dino_model

    @torch.no_grad()
    def _forward_dino(self, image: torch.Tensor) -> dict:
        assert (
            self._dino_backbone is not None
        ), "DINO backbone is not loaded. Please set config.load_dino=True."
        if self._load_method == "torch_hub":
            return self._dino_backbone.forward_features(image)
        elif self._load_method == "transformers":
            dino_output = self._dino_backbone(image)["last_hidden_state"]
            cls_token_norm = dino_output[:, 0, :].unsqueeze(1)
            storage_tokens = dino_output[:, 1:5, :]
            patch_tokens_norm = dino_output[:, 5:, :]
            return {
                "x_norm_clstoken": cls_token_norm.squeeze(1),
                "x_storage_tokens": storage_tokens,
                "x_norm_patchtokens": patch_tokens_norm,
            }
        else:
            raise ValueError(f"Unsupported dino_load_method: {self._load_method}")

    def build_bev_from_dino_tokens(
        self,
        dino_feature: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        dino_feature = self._dino_proj(dino_feature)  # [B, N, tf_d_model]
        dino_cls, dino_patch = torch.split(
            dino_feature,
            [5, self.config.dino_token_num - 5],
            dim=1,
        )

        patch_map = tokens_to_map(dino_patch, self.config.camera_height, self.config.camera_width)
        if self.config.use_cnn:
            bev_feature_upscale = self.dino_up_sampling_conv(patch_map)  # [B, tf_d_model, 32, 128]
            bev_feature = self.dino_down_sampling_conv(bev_feature_upscale)
            
            tokens_back = map_to_tokens(bev_feature)

            dino_feature = torch.cat([dino_cls, tokens_back], dim=1)  # [B, 5+N, tf_d_model]

        return bev_feature_upscale, dino_feature

    def forward(
        self,
        image: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:

        if self.config.load_dino:
            dino_output = self._forward_dino(image)
            cls_token = dino_output["x_norm_clstoken"].unsqueeze(1)  # [B, 1, C_embed]
            storage_tokens = dino_output["x_storage_tokens"]         # [B, 4, C_embed]
            patch_tokens = dino_output["x_norm_patchtokens"]         # [B, N, C_embed]

            dino_feature = torch.cat([cls_token, storage_tokens, patch_tokens], dim=1)  # [B, 5+N, C_embed]

        else:
            dino_feature = image
        return self.build_bev_from_dino_tokens(dino_feature)
