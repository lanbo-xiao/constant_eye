import os
from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
from nuplan.common.maps.abstract_map import SemanticMapLayer
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


@dataclass
class DiffusionDriveDinoConfig:
    """
    Global DiffusionDrive-DINO config.
    """

    # Trajectory / planning
    trajectory_sampling: TrajectorySampling = TrajectorySampling(time_horizon=4, interval_length=0.5)
    plan_anchor_path: str = os.environ.get("DIFFUSIONDRIVE_PLAN_ANCHOR_PATH", "")

    # Backbone & lidar
    latent: bool = True
    latent_rad_thresh: float = 4 * np.pi / 9

    max_height_lidar: float = 100.0
    pixels_per_meter: float = 4.0
    hist_max_per_pixel: int = 5

    lidar_min_x: float = -32
    lidar_max_x: float = 32
    lidar_min_y: float = -32
    lidar_max_y: float = 32

    lidar_split_height: float = 0.2
    use_ground_plane: bool = False
    lidar_seq_len: int = 1

    # Camera / image size (for DINO patch -> map reshape)
    camera_width: int = 1024
    camera_height: int = 256

    lidar_resolution_width: int = 256
    lidar_resolution_height: int = 256

    img_vert_anchors: int = 256 // 32
    img_horz_anchors: int = 1024 // 32
    lidar_vert_anchors: int = 256 // 32
    lidar_horz_anchors: int = 256 // 32

    # GPT-style image+LiDAR fusion (kept for compatibility, mainly unused in DINO version)
    block_exp: int = 4
    n_layer: int = 2  # Number of transformer layers used in the vision backbone
    n_head: int = 4
    n_scale: int = 4
    embd_pdrop: float = 0.1
    resid_pdrop: float = 0.1
    attn_pdrop: float = 0.1
    # Mean of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_mean: float = 0.0
    # Std of the normal distribution initialization for linear layers in the GPT
    gpt_linear_layer_init_std: float = 0.02
    # Initial weight of the layer norms in the gpt.
    gpt_layer_norm_init_weight: float = 1.0

    perspective_downsample_factor: int = 1
    transformer_decoder_join: bool = True
    detect_boxes: bool = True
    use_bev_semantic: bool = True
    use_semantic: bool = False
    use_depth: bool = False
    add_features: bool = True

    # ======================
    # DINO specific configs
    # ======================
    load_dino: bool = True
    freeze_dino: bool = True
    dino_load_method: str = "torch_hub"
    dino_model: str = "dinov3_vith16plus"
    dino_repo_path: str = os.environ.get("DINO_REPO_PATH", "")
    dino_weights_path: str = os.environ.get("DINO_WEIGHTS_PATH", "")
    dino_transformers_path: str = os.environ.get("DINO_TRANSFORMERS_PATH", "")
    return_intermediate_layers: bool = False
    intermediate_layer_index: int = 9

    dino_embed_dim: int = 1280
    patch_width: int = camera_width // 16
    patch_height: int = camera_height // 16
    dino_token_num: int = patch_width * patch_height + 5


    use_cnn: bool = True
    use_qformer: bool = False

    # Transformer (decoder)
    tf_d_model: int = 256
    tf_d_ffn: int = 1024
    tf_num_layers: int = 3
    tf_num_head: int = 8
    tf_dropout: float = 0.0

    # Detection / agents
    num_bounding_boxes: int = 30

    # Loss weights
    trajectory_weight: float = 12.0
    trajectory_cls_weight: float = 10.0
    trajectory_reg_weight: float = 8.0
    diff_loss_weight: float = 20.0
    agent_class_weight: float = 10.0
    agent_box_weight: float = 1.0
    bev_semantic_weight: float = 14.0
    use_ema: bool = False

    # BEV mapping
    bev_semantic_classes = {
        1: ("polygon", [SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION]),  # road
        2: ("polygon", [SemanticMapLayer.WALKWAYS]),  # walkways
        3: ("linestring", [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR]),  # centerline
        4: (
            "box",
            [
                TrackedObjectType.CZONE_SIGN,
                TrackedObjectType.BARRIER,
                TrackedObjectType.TRAFFIC_CONE,
                TrackedObjectType.GENERIC_OBJECT,
            ],
        ),  # static_objects
        5: ("box", [TrackedObjectType.VEHICLE]),  # vehicles
        6: ("box", [TrackedObjectType.PEDESTRIAN]),  # pedestrians
    }

    bev_pixel_width: int = lidar_resolution_width
    bev_pixel_height: int = lidar_resolution_height // 2
    bev_pixel_size: float = 0.25

    num_bev_classes: int = 7
    bev_features_channels: int = 64
    bev_down_sample_factor: int = 4
    bev_upsample_factor: int = 2

    # Optimizer / scheduler
    weight_decay: float = 1e-4
    lr_steps: List[int] = (70,)
    optimizer_type: str = "AdamW"
    scheduler_type: str = "MultiStepLR"
    cfg_lr_mult: float = 0.5
    T_max: int = 20
    opt_paramwise_cfg = {
        "name": {
            "image_encoder": {
                "lr_mult": cfg_lr_mult,
            }
        }
    }

    # Checkpoint
    ckpt_path: str = "ckpts/diffusiondrive_dino"

    @property
    def bev_semantic_frame(self) -> Tuple[int, int]:
        return (self.bev_pixel_height, self.bev_pixel_width)

    @property
    def bev_radius(self) -> float:
        values = [self.lidar_min_x, self.lidar_max_x, self.lidar_min_y, self.lidar_max_y]
        return max([abs(value) for value in values])
