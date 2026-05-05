import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.abstract_map import SemanticMapLayer

from navsim.agents.transfuser.transfuser_config import TransfuserConfig


@dataclass
class TransfuserDinoConfig(TransfuserConfig):
    """Global TransFuser-DINO config."""
    
    # DINO config
    load_dino: bool = False
    freeze_dino: bool = True
    dino_load_method: str = "torch_hub"  # "torch_hub" or "transformers"
    dino_model: str = "dinov3_vith16plus"
    dino_repo_path: str = os.environ.get("DINO_REPO_PATH", "")
    dino_weights_path: str = os.environ.get("DINO_WEIGHTS_PATH", "")
    return_intermediate_layers: bool = False
    intermediate_layer_index: int = 9

    # For transformers method
    dino_transformers_path: str = os.environ.get("DINO_TRANSFORMERS_PATH", "")
    
    # DINO feature dimension (should match dino_model embed_dim)
    dino_embed_dim: int = 1280  # for dinov3_vith16plus
    patch_width: int = TransfuserConfig.camera_width // 16
    patch_height: int = TransfuserConfig.camera_height // 16
    dino_token_num: int = patch_width * patch_height + 5

    #use cnn
    use_cnn: bool = True

    #use Qformer
    use_qformer: bool = False
    
    # Transformer
    tf_d_model: int = 256
    tf_d_ffn: int = 1024
    tf_num_layers: int = 3
    tf_num_head: int = 8
    tf_dropout: float = 0.0

    # bbox detection
    detect_boxes: bool = True

    # Checkpoint path
    ckpt_path: str = "ckpts_benchmark/transfuser_dino"
    
    # Learning rate scheduler
    scheduler: str = "cosine"  # "default", "cycle", "cosine", "step"
    T_max: int = 20
    weight_decay: float = 0.0001
