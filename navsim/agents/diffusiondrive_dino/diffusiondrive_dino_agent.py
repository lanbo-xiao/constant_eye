from typing import Any, List, Dict, Optional, Union

import pytorch_lightning as pl
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.diffusiondrive_dino.diffusiondrive_dino_config import DiffusionDriveDinoConfig
from navsim.agents.diffusiondrive_dino.diffusiondrive_dino_model_v2 import DiffusionDriveDinoModel
from navsim.agents.diffusiondrive_dino.diffusiondrive_dino_callback import DiffusionDriveDinoCallback
from navsim.agents.diffusiondrive_dino.diffusiondrive_dino_loss import diffusiondrive_dino_loss
from navsim.agents.diffusiondrive_dino.diffusiondrive_dino_features import (
    DiffusionDriveDinoFeatureBuilder,
    DiffusionDriveDinoTargetBuilder,
)
from navsim.common.dataclasses import SensorConfig
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder
from navsim.agents.diffusiondrive_dino.modules.scheduler import WarmupCosLR
from omegaconf import DictConfig, OmegaConf, open_dict
import torch.optim as optim
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
import os


def build_from_configs(obj, cfg: DictConfig, **kwargs):
    if cfg is None:
        return None
    cfg = cfg.copy()
    if isinstance(cfg, DictConfig):
        OmegaConf.set_struct(cfg, False)
    type_name = cfg.pop("type")
    return getattr(obj, type_name)(**cfg, **kwargs)


class DiffusionDriveDinoAgent(AbstractAgent):
    """Agent interface for DiffusionDrive-DINO."""

    def __init__(
        self,
        config: DiffusionDriveDinoConfig,
        lr: float,
        checkpoint_path: Optional[str] = None,
        trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5),
    ):
        """
        Initializes DiffusionDrive-DINO agent.
        :param config: global config of DiffusionDrive-DINO agent
        :param lr: learning rate during training
        :param checkpoint_path: optional path string to checkpoint, defaults to None
        """
        super().__init__(trajectory_sampling=trajectory_sampling)

        self._config = config
        self._lr = lr
        self._checkpoint_path = checkpoint_path
        self._model = DiffusionDriveDinoModel(config)

    def initialize(self) -> None:
        """Inherited, see superclass."""
        if self._checkpoint_path is None:
            return

        checkpoint = torch.load(self._checkpoint_path, map_location=torch.device("cpu"))
        raw_state: Dict[str, Any] = checkpoint["state_dict"]

        cleaned_state: Dict[str, Any] = {k.replace("agent.", ""): v for k, v in raw_state.items()}

        path_lower = self._checkpoint_path.lower()
        is_diffusiondrive_ckpt = "diffusiondrive" in path_lower and "dino" not in path_lower

        if is_diffusiondrive_ckpt:
            skip_prefixes = (
                "_transfuser_model._backbone",
                "_transfuser_model._bev_downscale",
                "_transfuser_model._keyval_embedding",
                "_transfuser_model._bev_semantic_head",
                "_transfuser_model.bev_proj",
            )

            def should_skip(old_key: str) -> bool:
                return any(
                    old_key == prefix or old_key.startswith(f"{prefix}.")
                    for prefix in skip_prefixes
                )

            mapped_state: Dict[str, Any] = {}
            for key, value in cleaned_state.items():
                if should_skip(key):
                    continue
                new_key = key.replace("_transfuser_model.", "_model.", 1)
                mapped_state[new_key] = value
            missing_keys, unexpected_keys = self.load_state_dict(mapped_state, strict=False)
            print("missing_keys: ", missing_keys)
            print("unexpected_keys: ", unexpected_keys)
        else:
            missing_keys, unexpected_keys = self.load_state_dict(cleaned_state, strict=False)
            print("missing_keys: ", missing_keys)
            print("unexpected_keys: ", unexpected_keys)

    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def get_sensor_config(self) -> SensorConfig:
        """Inherited, see superclass."""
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
            lidar_pc=False,
        )

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        """Inherited, see superclass."""
        return [DiffusionDriveDinoTargetBuilder(config=self._config)]

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        """Inherited, see superclass."""
        return [DiffusionDriveDinoFeatureBuilder(config=self._config)]

    def forward(self, features: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Inherited, see superclass."""
        return self._model(features, targets=targets)

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        predictions: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Inherited, see superclass."""
        return diffusiondrive_dino_loss(targets, predictions, self._config)

    def get_optimizers(self) -> Union[Optimizer, Dict[str, Union[Optimizer, LRScheduler]]]:
        """Inherited, see superclass."""
        return self.get_coslr_optimizers()

    def get_step_lr_optimizers(self):
        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self._lr, weight_decay=self._config.weight_decay)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=self._config.lr_steps, gamma=0.1)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def get_coslr_optimizers(self):
        optimizer_cfg = dict(
            type=self._config.optimizer_type,
            lr=self._lr,
            weight_decay=self._config.weight_decay,
            paramwise_cfg=self._config.opt_paramwise_cfg,
        )
        scheduler_cfg = dict(
            type=self._config.scheduler_type,
            milestones=self._config.lr_steps,
            gamma=0.1,
        )

        optimizer_cfg = DictConfig(optimizer_cfg)
        scheduler_cfg = DictConfig(scheduler_cfg)

        with open_dict(optimizer_cfg):
            paramwise_cfg = optimizer_cfg.pop("paramwise_cfg", None)

        if paramwise_cfg:
            params = []
            pgs = [[] for _ in paramwise_cfg["name"]]

            for k, v in self._model.named_parameters():
                in_param_group = True
                for i, (pattern, pg_cfg) in enumerate(paramwise_cfg["name"].items()):
                    if pattern in k:
                        pgs[i].append(v)
                        in_param_group = False
                if in_param_group:
                    params.append(v)
        else:
            params = self._model.parameters()

        optimizer = build_from_configs(optim, optimizer_cfg, params=params)

        if paramwise_cfg:
            for pg, (_, pg_cfg) in zip(pgs, paramwise_cfg["name"].items()):
                cfg: Dict[str, Any] = {}
                if "lr_mult" in pg_cfg:
                    cfg["lr"] = optimizer_cfg["lr"] * pg_cfg["lr_mult"]
                optimizer.add_param_group({"params": pg, **cfg})

        scheduler = WarmupCosLR(
            optimizer=optimizer,
            lr=self._lr,
            min_lr=1e-6,
            epochs=self._config.T_max,
            warmup_epochs=3,
        )

        if "interval" in scheduler_cfg:
            scheduler = {"scheduler": scheduler, "interval": scheduler_cfg["interval"]}

        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def get_training_callbacks(self) -> List[pl.Callback]:
        """Inherited, see superclass."""    
        from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
        
        checkpoint_callback = ModelCheckpoint(
            save_top_k=10,
            monitor="val/loss",
            mode="min",
            dirpath=f"{os.environ.get('NAVSIM_EXP_ROOT')}/{self._config.ckpt_path}/",
            filename="{epoch:02d}-{step:04d}",
        )
        
        early_stop_callback = EarlyStopping(
            monitor='val/loss',
            patience=15,
            mode='min',
            verbose=True
        )
        
        return [checkpoint_callback, early_stop_callback]

