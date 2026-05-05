from typing import Any, Dict, List, Optional, Union

import pytorch_lightning as pl
import torch
import os
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, OneCycleLR, CosineAnnealingLR, StepLR

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.transfuser_dino.transfuser_dino_config import TransfuserDinoConfig
from navsim.agents.transfuser_dino.transfuser_dino_features import TransfuserDinoFeatureBuilder, TransfuserDinoTargetBuilder
from navsim.agents.transfuser_dino.transfuser_dino_loss import transfuser_dino_loss
from navsim.agents.transfuser_dino.transfuser_dino_model import TransfuserDinoModel
from navsim.common.dataclasses import SensorConfig
from navsim.agents.diffusiondrive_dino.modules.scheduler import WarmupCosLR
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder


class TransfuserDinoAgent(AbstractAgent):
    """Agent interface for TransFuser-DINO baseline."""

    def __init__(
        self,
        config: TransfuserDinoConfig,
        lr: float,
        checkpoint_path: Optional[str] = None,
        trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5),
    ):
        """
        Initializes TransFuser-DINO agent.
        :param config: global config of TransFuser-DINO agent
        :param lr: learning rate during training
        :param checkpoint_path: optional path string to checkpoint, defaults to None
        :param trajectory_sampling: trajectory sampling specification
        """
        super().__init__(trajectory_sampling)

        self._config = config
        self._lr = lr

        self._checkpoint_path = checkpoint_path
        self._transfuser_dino_model = TransfuserDinoModel(self._trajectory_sampling, config)

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def initialize(self) -> None:
        """Inherited, see superclass."""
        if self._checkpoint_path is None:
            return
        
        state_dict: Dict[str, Any] = torch.load(self._checkpoint_path, map_location=torch.device("cpu"))["state_dict"]

        cleaned_state = {k.replace("agent.", ""): v for k, v in state_dict.items()}

        path_lower = self._checkpoint_path.lower()
        is_transfuser_ckpt = "transfuser" in path_lower and "dino" not in path_lower

        if is_transfuser_ckpt:
            transferable_prefixes = [
                "_transfuser_model._query_embedding",
                "_transfuser_model._tf_decoder",
                "_transfuser_model._agent_head",
                "_transfuser_model._trajectory_head",
                "_transfuser_model._status_encoding",
            ]
            mapped_state: Dict[str, Any] = {}
            for key, value in cleaned_state.items():
                if any(key.startswith(prefix) for prefix in transferable_prefixes):
                    new_key = key.replace("_transfuser_model.", "_transfuser_dino_model.", 1)
                    mapped_state[new_key] = value
            self.load_state_dict(mapped_state, strict=False)
        else:
            self.load_state_dict(cleaned_state, strict=False)

    def get_sensor_config(self) -> SensorConfig:
        """Inherited, see superclass."""
        # NOTE: Transfuser-DINO only uses current frame (with index 3 by default)
        history_steps = [3]
        return SensorConfig(
            cam_f0=history_steps,
            cam_l0=history_steps,
            cam_l1=False,
            cam_l2=False,
            cam_r0=history_steps,
            cam_r1=False,
            cam_r2=False,
            cam_b0=False,
            lidar_pc=history_steps if not self._config.latent else False,
        )

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        """Inherited, see superclass."""
        return [TransfuserDinoTargetBuilder(trajectory_sampling=self._trajectory_sampling, config=self._config)]

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        """Inherited, see superclass."""
        return [TransfuserDinoFeatureBuilder(config=self._config)]

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        return self._transfuser_dino_model(features)

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        predictions: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Inherited, see superclass."""
        return transfuser_dino_loss(targets, predictions, self._config)

    def get_optimizers(
        self,
    ) -> Union[Optimizer, Dict[str, Union[Optimizer, LRScheduler]]]:
        """Inherited, see superclass."""
        
        if self._config.freeze_dino:
            trainable_params = [
                param for name, param in self._transfuser_dino_model.named_parameters()
                if not name.startswith('_backbone._dino_backbone')
            ]
        else:
            trainable_params = [
                param for name, param in self._transfuser_dino_model.named_parameters()
            ]
        
        if self._config.scheduler == 'default':
            return torch.optim.AdamW(trainable_params, lr=self._lr, weight_decay=self._config.weight_decay)
        elif self._config.scheduler == 'cycle':
            optim = torch.optim.AdamW(trainable_params, lr=self._lr, weight_decay=self._config.weight_decay)
            return {
                "optimizer": optim,
                "lr_scheduler": OneCycleLR(
                    optim,
                    max_lr=self._lr,
                    total_steps=10 * 333  # 10 epochs, 333 steps per epoch
                )
            }
        elif self._config.scheduler == 'cosine':
            optim = torch.optim.AdamW(trainable_params, lr=self._lr, weight_decay=self._config.weight_decay)
            return {
                "optimizer": optim,
                "lr_scheduler": WarmupCosLR(
                    optimizer=optim,
                    lr=self._lr,
                    min_lr=1e-5,
                    epochs=self._config.T_max,
                    warmup_epochs=3,
                )
            }
        elif self._config.scheduler == 'step':
            optim = torch.optim.AdamW(trainable_params, lr=self._lr, weight_decay=self._config.weight_decay)
            return {
                "optimizer": optim,
                "lr_scheduler": StepLR(
                    optim,
                    step_size=30,
                    gamma=0.1
                )
            }
        else:
            raise ValueError(f'Unsupported lr scheduler: {self._config.scheduler}')

    def get_training_callbacks(self) -> List[pl.Callback]:
        """Inherited, see superclass."""
        from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
        from navsim.agents.transfuser.transfuser_callback import TransfuserCallback
        
        checkpoint_callback = ModelCheckpoint(
            save_top_k=20,
            monitor="val/loss",
            mode="min",
            dirpath=f"{os.environ.get('NAVSIM_EXP_ROOT')}/{self._config.ckpt_path}/",
            filename="{epoch:02d}-{step:04d}",
        )
        
        # early_stop_callback = EarlyStopping(
        #     monitor='val/loss',
        #     patience=10,
        #     mode='min',
        #     verbose=True
        # )
        
        # transfuser_callback = TransfuserCallback(self._config)
        
        return [checkpoint_callback]

