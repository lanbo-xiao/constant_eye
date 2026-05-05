import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import gzip
import pickle
from concurrent.futures import ThreadPoolExecutor
import threading

import hydra
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from nuplan.planning.utils.multithreading.worker_pool import WorkerPool
from nuplan.planning.utils.multithreading.worker_utils import worker_map
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import tqdm

from navsim.agents.abstract_agent import AbstractAgent
from navsim.planning.training.dataset import CacheOnlyDataset

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/training"
CONFIG_NAME = "default_training"


def save_dino_feature_async(data_to_save):
    token, dino_feature, input_token_path, output_token_path = data_to_save
    
    try:
        output_token_path.mkdir(parents=True, exist_ok=True)
        
        input_feature_file = input_token_path / "dino_feature.gz"
        output_feature_file = output_token_path / "dino_feature.gz"
        
        with gzip.open(input_feature_file, 'rb') as f:
            data_dict = pickle.load(f)
        
        # otherwise, the dino_feature will be too large to save
        dino_feature = torch.tensor(dino_feature.numpy())
        data_dict['dino_feature'] = dino_feature
        
        with gzip.open(output_feature_file, 'wb', compresslevel=1) as f:
            pickle.dump(data_dict, f)
        
        input_target_file = input_token_path / "dino_target.gz"
        output_target_file = output_token_path / "dino_target.gz"
        
        if input_target_file.exists() and not output_target_file.exists():
            import shutil
            shutil.copy2(input_target_file, output_target_file)
        
        return True
    except Exception as e:
        logger.error(f"Error saving {token}: {e}")
        return False


def augment_cache_with_dino(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Optional[Any]]:
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    
    log_names = [a["log_file"] for a in args]
    cfg: DictConfig = args[0]["cfg"]
    
    input_cache_path = Path(cfg.cache_path)
    output_cache_path = Path(cfg.get('output_path', str(cfg.cache_path).replace(
        'navtrain_cache_only_image_traj',
        'navtrain_cache_dino_feature_traj'
    )))
    
    agent: AbstractAgent = instantiate(cfg.agent)
    
    gpu_id = os.getpid() % 8
    device = torch.device(f'cuda:{gpu_id}')
    logger.info(f"Worker PID={os.getpid()} assigned to GPU {gpu_id}")
    
    dino_model = agent._model._dino_backbone.to(device)
    
    cache_dataset = CacheOnlyDataset(
        cache_path=str(input_cache_path),
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=log_names,
    )
    
    batch_size = cfg.get('dino_batch_size', 50)
    cache_loader = DataLoader(
        cache_dataset,
        batch_size=batch_size,
        num_workers=8,
        shuffle=False,
        pin_memory=True,  
    )
    
    io_thread_pool = ThreadPoolExecutor(max_workers=8)
    
    logger.info(f"Processing {len(cache_dataset)} samples in thread_id={thread_id}, node_id={node_id}")
    
    processed = 0
    skipped = 0
    
    for batch in tqdm(cache_loader, desc=f"Worker {thread_id[:8]}"):
        features, targets, tokens = batch
        
        if 'image_list' not in features:
            continue
        
        tokens_to_process = []
        indices_to_process = []
        
        for idx, token in enumerate(tokens):
            input_token_path = cache_dataset._valid_cache_paths[token]
            output_token_path = output_cache_path / input_token_path.relative_to(input_cache_path)
            
            output_feature_file = output_token_path / "dino_feature.gz"
            output_target_file = output_token_path / "dino_target.gz"
            
            if output_feature_file.exists() and output_target_file.exists():
                skipped += 1
            else:
                tokens_to_process.append(token)
                indices_to_process.append(idx)
        
        if not tokens_to_process:
            continue
        
        # NOTE now only use the last 2 images for DINOv3 feature extraction
        image_list = features['image_list'][indices_to_process].to(device)  # [b, 2, 3, 256, 1024]
        image_list = image_list[:, -2:]
        
        with torch.no_grad():
            # Reshape to [b*4, 3, 256, 1024] for batch processing
            b, num_images = image_list.shape[:2]
            images_flat = image_list.reshape(b * num_images, *image_list.shape[2:])
            
            dino_output = dino_model.forward_features(images_flat)
            
            cls_token = dino_output['x_norm_clstoken'].unsqueeze(1)
            storage_tokens = dino_output['x_storage_tokens']
            patch_tokens = dino_output['x_norm_patchtokens']
            
            dino_features_flat = torch.cat([cls_token, storage_tokens, patch_tokens], dim=1)
            
            dino_features = dino_features_flat.reshape(b, num_images, *dino_features_flat.shape[1:]).cpu()
        
        io_tasks = []
        for batch_idx, (token, original_idx) in enumerate(zip(tokens_to_process, indices_to_process)):
            input_token_path = cache_dataset._valid_cache_paths[token]
            output_token_path = output_cache_path / input_token_path.relative_to(input_cache_path)
            
            io_tasks.append((
                token,
                dino_features[batch_idx],
                input_token_path,
                output_token_path
            ))
        
        if io_tasks:
            futures = [io_thread_pool.submit(save_dino_feature_async, task) for task in io_tasks]
            
            for future in futures:
                if future.result():
                    processed += 1
                else:
                    logger.warning("Failed to save some features")
    
    io_thread_pool.shutdown(wait=True)
    
    logger.info(f"Worker {thread_id[:8]}: Processed {processed}, Skipped {skipped} (already exists)")
    return []


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    pl.seed_everything(0, workers=True)
    
    input_cache_path = Path(cfg.cache_path)
    assert input_cache_path.exists(), f"Cache path {input_cache_path} does not exist"
    
    if hasattr(cfg, 'output_path') and cfg.output_path:
        output_cache_path = Path(cfg.output_path)
    else:
        output_cache_path = Path(str(cfg.cache_path).replace(
            'navtrain_cache_only_image_traj',
            'navtrain_cache_dino_feature_traj'
        ))
    
    output_cache_path.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Input cache: {input_cache_path}")
    logger.info(f"Output cache: {output_cache_path}")
    
    logger.info("Building Worker")
    worker: WorkerPool = instantiate(cfg.worker)
    
    log_dirs = [d.name for d in input_cache_path.iterdir() if d.is_dir()]
    
    data_points = [
        {
            "cfg": cfg,
            "log_file": log_name,
        }
        for log_name in log_dirs
    ]
    
    logger.info(f"Processing {len(log_dirs)} log directories")
    
    _ = worker_map(worker, augment_cache_with_dino, data_points)
    
    logger.info("Finished augmenting cache with DINOv3 features")


if __name__ == "__main__":
    main()
