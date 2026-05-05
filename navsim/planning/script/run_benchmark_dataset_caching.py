import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import hydra
import pytorch_lightning as pl
from hydra.utils import instantiate
from nuplan.planning.utils.multithreading.worker_pool import WorkerPool
from nuplan.planning.utils.multithreading.worker_utils import worker_map
from omegaconf import DictConfig

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
from navsim.planning.training.dataset import BenchmarkDataset

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"

# Appearance names matching run_pdm_score_benchmark_gpu.py
APPEARANCE_NAMES = [
    "original",
    "carla_toy_like",
    "dappled_light",
    "dawn_sunrise",
    "digital_noise",
    "dusk_sunset",
    "heavy_rain",
    "heavy_snow",
    "light_dust",
    "motion_blur",
    "vintage_photo",
]


def cache_benchmark_features(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Optional[Any]]:
    """
    Helper function to cache features and targets for benchmark dataset (with multiple appearances).
    :param args: arguments for caching
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]
    benchmark_appearance_path = Path(cfg.train_test_split.benchmark_appearance_path)
    appearance_names = cfg.train_test_split.get("appearance_names", APPEARANCE_NAMES)

    agent: AbstractAgent = instantiate(cfg.agent)

    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        original_sensor_path=Path(cfg.original_sensor_path) if cfg.get("original_sensor_path") else None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )
    logger.info(f"Extracted {len(scene_loader.tokens)} scenarios for thread_id={thread_id}, node_id={node_id}.")

    # Create BenchmarkDataset
    dataset = BenchmarkDataset(
        scene_loader=scene_loader,
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        benchmark_appearance_path=benchmark_appearance_path,
        appearance_names=appearance_names,
        cache_path=cfg.cache_path,
    )

    # Cache all token-appearance pairs
    logger.info(f"Starting to cache {len(dataset)} samples (tokens x appearances) for thread_id={thread_id}, node_id={node_id}.")
    dataset.cache_dataset()
    logger.info(f"Finished caching for thread_id={thread_id}, node_id={node_id}.")
    
    return []


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for benchmark dataset caching script.
    This script caches features and targets for all token-appearance combinations.
    :param cfg: omegaconf dictionary
    """
    logger.info("Global Seed set to 0")
    pl.seed_everything(0, workers=True)

    # Assert that benchmark_appearance_path is provided
    benchmark_appearance_path = cfg.train_test_split.get("benchmark_appearance_path")
    assert benchmark_appearance_path is not None, "benchmark_appearance_path must be provided for benchmark dataset caching"
    benchmark_appearance_path = Path(benchmark_appearance_path)
    assert benchmark_appearance_path.exists(), f"benchmark_appearance_path does not exist: {benchmark_appearance_path}"
    
    appearance_names = cfg.train_test_split.get("appearance_names", APPEARANCE_NAMES)
    logger.info(f"Running benchmark dataset caching with appearance path: {benchmark_appearance_path}")
    logger.info(f"Processing {len(appearance_names)} appearances: {appearance_names}")

    logger.info("Building Worker")
    worker: WorkerPool = instantiate(cfg.worker)
    
    agent: AbstractAgent = instantiate(cfg.agent)

    logger.info("Building SceneLoader")
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    data_path = Path(cfg.navsim_log_path)
    original_sensor_path = Path(cfg.original_sensor_path) if cfg.get("original_sensor_path") else None
    scene_loader = SceneLoader(
        original_sensor_path=original_sensor_path,
        data_path=data_path,
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_no_sensors(),
    )
    
    total_samples = len(scene_loader) * len(appearance_names)
    logger.info(f"Extracted {len(scene_loader)} scenarios for benchmark dataset")
    logger.info(f"Total samples to cache: {total_samples} (tokens x appearances)")

    data_points = [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_list,
        }
        for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items()
    ]

    _ = worker_map(worker, cache_benchmark_features, data_points)
    logger.info(f"Finished caching {total_samples} samples for benchmark dataset")


if __name__ == "__main__":
    main()

