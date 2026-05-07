"""Optional DR training backend for cache-filtered NAVDream appearance subsets.

This script is not used by the default baseline/DINO training wrapper unless
explicitly selected with TRAIN_MODE=dr or TRAIN_SCRIPT=run_training_navdream_appearance.py.
"""

import logging
import os
from typing import List

import hydra
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from navsim.agents.abstract_agent import AbstractAgent
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.training.dataset import CacheOnlyDataset

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"

DEFAULT_DR_TRAIN_APPEARANCES = [
    "original",
    "carla_toy_like",
    "dawn_sunrise",
    "heavy_snow",
    "light_dust",
    "motion_blur",
]

# Alternative held-out appearance group used by some DR analyses:
# [
#     "original",
#     "dappled_light",
#     "digital_noise",
#     "dusk_sunset",
#     "heavy_rain",
#     "vintage_photo",
# ]


def _normalize_appearance_names(raw_value) -> List[str]:
    if raw_value is None:
        return list(DEFAULT_DR_TRAIN_APPEARANCES)
    if isinstance(raw_value, str):
        return [item.strip() for item in raw_value.split(",") if item.strip()]
    return [str(item).strip() for item in raw_value if str(item).strip()]


def get_train_appearance_names(cfg: DictConfig) -> List[str]:
    """Resolve the DR appearance subset from Hydra or environment overrides."""
    cfg_value = cfg.get("train_appearance_names", None)
    env_value = os.environ.get("DR_TRAIN_APPEARANCES")
    return _normalize_appearance_names(cfg_value if cfg_value is not None else env_value)


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for training an agent.
    :param cfg: omegaconf dictionary
    """
    torch.set_float32_matmul_precision('high')
    
    pl.seed_everything(cfg.seed, workers=True)
    logger.info(f"Global Seed set to {cfg.seed}")

    logger.info(f"Path where all results are stored: {cfg.output_dir}")

    logger.info("Building Agent")
    agent: AbstractAgent = instantiate(cfg.agent)

    if agent._checkpoint_path is not None:
        agent.initialize()

    logger.info("Building Lightning Module")
    lightning_module = AgentLightningModule(
        agent=agent,
    )

    if not cfg.use_cache_without_dataset:
        raise ValueError(
            "DR appearance training expects a precomputed NAVDream appearance cache. "
            "Set USE_CACHE_WITHOUT_DATASET=true and build it with scripts/training/run_navdream_cache.sh."
        )

    train_appearance_names = get_train_appearance_names(cfg)
    logger.info("DR train appearances: %s", train_appearance_names)

    logger.info("Using cached data without building SceneLoader")
    assert (
        not cfg.force_cache_computation
    ), "force_cache_computation must be False when using cached data without building SceneLoader"
    assert (
        cfg.cache_path is not None
    ), "cache_path must be provided when using cached data without building SceneLoader"
    train_data = CacheOnlyDataset(
        cache_path=cfg.cache_path,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=cfg.train_val_test_splits.train_logs,
        train_appearance_names=train_appearance_names,
    )
    val_data = CacheOnlyDataset(
        cache_path=cfg.cache_path,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=cfg.train_val_test_splits.val_logs,
        train_appearance_names=train_appearance_names,
    )
    if len(train_data) == 0 or len(val_data) == 0:
        raise RuntimeError(
            "No DR training samples were found. Check cache_path, train_val_test_splits, "
            "and DR_TRAIN_APPEARANCES/train_appearance_names."
        )

    logger.info("Building Datasets")

    train_dataloader = DataLoader(train_data, **cfg.dataloader.params, shuffle=True)
    logger.info("Num training samples: %d", len(train_data))
    val_dataloader = DataLoader(val_data, **cfg.dataloader.params, shuffle=False)
    logger.info("Num validation samples: %d", len(val_data))

    logger.info("Building Trainer")
    trainer = pl.Trainer(**cfg.trainer.params, sync_batchnorm=True, callbacks=agent.get_training_callbacks())

    logger.info("Starting Training")
    trainer.fit(
        model=lightning_module,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )


if __name__ == "__main__":
    main()
