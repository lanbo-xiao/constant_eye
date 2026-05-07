import sys
import os
import copy
import multiprocessing as mp
import logging
from pathlib import Path
from typing import Dict, List, Optional

import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from nuplan.planning.script.builders.logging_builder import build_logger
from omegaconf import DictConfig
from PIL import Image

depth_anything_src = os.environ.get("DEPTH_ANYTHING_SRC")
if depth_anything_src:
    sys.path.append(depth_anything_src)

from navsim.common.dataclasses import Scene, SensorConfig
from navsim.common.dataloader import SceneFilter, SceneLoader

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score_gpu"

# APPEARANCE_NAMES = [
#     "original",
#     "noise",
#     "yellow",
#     # "translation",
#     "rotation_1",
#     "rotation_2",
#     "rotation_3",
#     "rotation_4",
#     "rotation_5",
#     "translation_0p01",
#     "translation_0p02",
#     "translation_0p03",
#     "translation_0p04",
#     "translation_0p05",
#     "tint_blue",
#     "tint_red",
#     "tint_green",
#     "tint_cyan",
#     "tint_magenta",
#     "tint_orange",
#     "tint_purple",
#     "tint_teal",
# ]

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

class DepthEstimationDataset(torch.utils.data.Dataset):
    """
    Custom Dataset class for NAVDream (token, appearance) combinations.
    For each token, it generates data points for all appearances.
    Index calculation: idx = token_idx * num_appearances + appearance_idx
    """
    def __init__(
        self,
        scene_loader: SceneLoader,
        navdream_appearance_path: Path,
        appearance_names: List[str],
        is_cosmos: bool = False,
    ):
        super().__init__()
        self._scene_loader = scene_loader
        self._navdream_appearance_path = navdream_appearance_path
        self._appearance_names = appearance_names
        self._is_cosmos = is_cosmos
        self._global_pose: Optional[Dict[str, np.ndarray]] = None

    def _compute_extrinsics_intrinsics_for_token(self, token: str) -> Dict[str, np.ndarray]:
        """
        Compute camera extrinsics/intrinsics for Depth-Anything-3 multi-view inference.

        We treat `cam_f0` as the world origin, and compute each camera's w2c matrix
        (world -> camera) from navsim calibration `sensor2lidar`.

        `sensor2lidar` is used in this repo as: p_lidar = R_s2l @ p_cam + t_s2l
        (camera -> lidar). Therefore lidar -> camera is its inverse.

        If world == cam_f0:
          p_cam_i = R_i^T ( R_f p_world + t_f - t_i )
        => R_w2c_i = R_i^T R_f
           t_w2c_i = R_i^T (t_f - t_i)
        """
        scene = self._scene_loader.get_scene_from_token(token)
        frame_idx = scene.scene_metadata.num_history_frames - 1
        cameras = scene.frames[frame_idx].cameras

        def _get_cam(cam_obj: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            R = getattr(cam_obj, "sensor2lidar_rotation")
            t = getattr(cam_obj, "sensor2lidar_translation")
            K = getattr(cam_obj, "intrinsics")
            if R is None or t is None or K is None:
                raise ValueError(
                    f"Missing calibration for token={token}: R={R is None}, t={t is None}, K={K is None}"
                )
            R = np.asarray(R, dtype=np.float32)
            t = np.asarray(t, dtype=np.float32).reshape(3,)
            K = np.asarray(K, dtype=np.float32)
            if R.shape != (3, 3):
                raise ValueError(f"sensor2lidar_rotation shape must be (3,3), got {R.shape}")
            if K.shape[0:2] != (3, 3):
                raise ValueError(f"intrinsics shape must be (3,3, ...), got {K.shape}")
            return R, t, K

        R_f, t_f, K_f = _get_cam(cameras.cam_f0)
        R_l, t_l, K_l = _get_cam(cameras.cam_l0)
        R_r, t_r, K_r = _get_cam(cameras.cam_r0)

        def _w2c(R_i: np.ndarray, t_i: np.ndarray) -> np.ndarray:
            R_w2c = R_i.T @ R_f
            t_w2c = R_i.T @ (t_f - t_i)
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = R_w2c
            T[:3, 3] = t_w2c
            return T

        # Order must match images order: [L0, F0, R0]
        extrinsics_w2c = np.stack([_w2c(R_l, t_l), _w2c(R_f, t_f), _w2c(R_r, t_r)], axis=0)  # (3,4,4)
        intrinsics = np.stack([K_l, K_f, K_r], axis=0)  # (3,3,3)

        return {"extrinsics_w2c": extrinsics_w2c, "intrinsics": intrinsics}

    def _get_pose_cached(self, token: str) -> Dict[str, np.ndarray]:
        # Compute on first request, then reuse for all tokens.
        if self._global_pose is None:
            self._global_pose = self._compute_extrinsics_intrinsics_for_token(token)
        return self._global_pose
    
    def __len__(self) -> int:
        """
        Return total number of samples: num_tokens * num_appearances
        """
        return len(self._scene_loader) * len(self._appearance_names)

    
    def __getitem__(self, idx: int):
        """
        Get item by index.
        Index 0 to (num_appearances-1) correspond to first token's different appearances.
        Index num_appearances to (2*num_appearances-1) correspond to second token's different appearances.
        And so on.
        """
        num_appearances = len(self._appearance_names)
        token_idx = idx // num_appearances
        appearance_idx = idx % num_appearances
        
        token = self._scene_loader.tokens[token_idx]
        appearance = self._appearance_names[appearance_idx]
        
        # Get scene
        scene = self._scene_loader.get_scene_from_token(token)
        frame_idx = scene.scene_metadata.num_history_frames - 1
        log_name = scene.scene_metadata.log_name
        
        # For "original" appearance, use the original images without replacement
        if appearance == "original":
            cameras = scene.frames[frame_idx].cameras
        else:
            # For other appearances, replace images with NAVDream appearance images
            # Construct paths to appearance images
            if self._is_cosmos:
                # Cosmos benchmark layout is flat:
                #   <root>/<token>_<VIEW>_<appearance>.jpg
                appearance_base = self._navdream_appearance_path
                f0_path = appearance_base / f"{token}_F0_{appearance}.jpg"
                r0_path = appearance_base / f"{token}_R0_{appearance}.jpg"
                l0_path = appearance_base / f"{token}_L0_{appearance}.jpg"
            else:
                # Default NAVDream layout:
                #   <root>/<log_name>/<token>/<VIEW>/<appearance>.jpg
                appearance_base = self._navdream_appearance_path / log_name / token
                f0_path = appearance_base / "F0" / f"{appearance}.jpg"
                r0_path = appearance_base / "R0" / f"{appearance}.jpg"
                l0_path = appearance_base / "L0" / f"{appearance}.jpg"
            
            # Replace images with appearance images
            scene_copy: Scene = copy.deepcopy(self._scene_loader.get_scene_from_token(token))
            scene_copy.frames[frame_idx].cameras.cam_f0.image = np.array(Image.open(f0_path))
            scene_copy.frames[frame_idx].cameras.cam_l0.image = np.array(Image.open(l0_path))
            scene_copy.frames[frame_idx].cameras.cam_r0.image = np.array(Image.open(r0_path))
            scene_copy.frames[frame_idx].cameras.cam_f0.camera_path_full = f0_path
            scene_copy.frames[frame_idx].cameras.cam_l0.camera_path_full = l0_path
            scene_copy.frames[frame_idx].cameras.cam_r0.camera_path_full = r0_path
            scene_for_depth = scene_copy
            cameras = scene_for_depth.frames[frame_idx].cameras
        
        pose = self._get_pose_cached(token)
        images = [cameras.cam_l0.image, cameras.cam_f0.image, cameras.cam_r0.image]

        return {
            "token": token,
            "appearance": appearance,
            "log_name": log_name,
            "images": images,  # [L0, F0, R0]
            "extrinsics_w2c": pose["extrinsics_w2c"],  # (3,4,4), world=cam_f0
            "intrinsics": pose["intrinsics"],  # (3,3,3)
        }


def _depth_worker(
    rank: int,
    device_index: int,
    dataset: torch.utils.data.Dataset,
    start_idx: int,
    end_idx: int,
    depth_model_dir: str,
    process_res: int,
    max_items: int,
    view_names: List[str],
    out_root: Path,
    use_extrinsics: bool,
    only_F0: bool,
) -> None:
    """
    Worker process for depth inference.
    Each worker instantiates its own DepthAnything3 model.
    """
    if torch.cuda.is_available():
        torch.cuda.set_device(device_index)
        device = f"cuda:{device_index}"
    else:
        device = "cpu"

    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.export.depth_vis import export_to_depth_vis

    print(
        f"[DepthWorker] rank={rank} device={device} idx_range=[{start_idx},{end_idx})",
        flush=True,
    )

    model = DepthAnything3.from_pretrained(depth_model_dir).to(device=device)
    model.eval()

    def _scale_intrinsics_for_process_res(
        images_list: List[np.ndarray],
        intrinsics_arr: np.ndarray,
        proc_res: int,
    ) -> np.ndarray:
        scaled = intrinsics_arr.astype(np.float32, copy=True)
        for i, img in enumerate(images_list):
            h, w = img.shape[:2]
            if h <= 0 or w <= 0:
                continue
            long_edge = max(h, w)
            scale = float(proc_res) / float(long_edge)
            new_h = max(1, int(round(h * scale)))
            new_w = max(1, int(round(w * scale)))
            sx = float(new_w) / float(w)
            sy = float(new_h) / float(h)

            # K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
            scaled[i, 0, 0] *= sx  # fx
            scaled[i, 1, 1] *= sy  # fy
            scaled[i, 0, 2] *= sx  # cx
            scaled[i, 1, 2] *= sy  # cy
        return scaled

    processed = 0
    for idx in range(start_idx, end_idx):
        item = dataset[idx]
        token = item["token"]
        appearance = item["appearance"]
        log_name = item["log_name"]
        images = item["images"]  # [L0, F0, R0] (list of np.ndarray)
        extrinsics = item["extrinsics_w2c"]
        intrinsics = item["intrinsics"]
        intrinsics_scaled = _scale_intrinsics_for_process_res(images, intrinsics, process_res)

        out_dir = out_root / log_name / token / appearance

        # Use presence of depth_R0 as completion marker
        # if Path(out_dir / "depth_R0.npy").exists():
        #     continue

        out_dir.mkdir(parents=True, exist_ok=True)

        prediction = model.inference(
            [images[1]] if only_F0 else images,
            process_res=process_res,
            extrinsics=extrinsics if use_extrinsics else None,
            intrinsics=intrinsics_scaled if use_extrinsics else None,
        )

        # Visualization + export
        export_to_depth_vis(prediction, str(out_dir))

        for view_idx, view_name in enumerate(view_names):
            np.save(out_dir / f"depth_{view_name}.npy", prediction.depth[view_idx])

        processed += 1
        if max_items > 0 and processed >= max_items:
            break

    print(f"[DepthWorker] rank={rank} done. processed={processed}", flush=True)


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    :param cfg: omegaconf dictionary
    """
    build_logger(cfg)

    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    sensor_config = SensorConfig(
            cam_f0=[3],
            cam_l0=[3],
            cam_l1=[],
            cam_l2=[],
            cam_r0=[3],
            cam_r1=[],
            cam_r2=[],
            cam_b0=[],
            lidar_pc=[],
        )

    scene_loader_inference = SceneLoader(
        original_sensor_path=Path(cfg.original_sensor_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=sensor_config,
    )

    #TODO
    is_cosmos = True

    navdream_appearance_path = cfg.train_test_split.get("navdream_appearance_path")
    assert navdream_appearance_path is not None, "navdream_appearance_path must be provided for NAVDream depth estimation"

    dataset = DepthEstimationDataset(
        scene_loader=scene_loader_inference,
        navdream_appearance_path=Path(navdream_appearance_path),
        appearance_names=APPEARANCE_NAMES,
        is_cosmos=is_cosmos,
    )

    depth_model_dir = os.environ.get(
        "DEPTH_ANYTHING_MODEL_DIR",
        "models/depth_anything/DA3NESTED-GIANT-LARGE-1.1/",
    )
    # process_res = 1920
    #TODO
    process_res = 504   
    max_items = 2000  # 0 means no limit
    use_extrinsics = False
    only_F0 = False

    view_names = ["F0"] if only_F0 else ["L0", "F0", "R0"]  # matches dataset order [L0, F0, R0]
    out_root = Path(cfg.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)


    num_appearances = len(APPEARANCE_NAMES)
    total_tokens = len(scene_loader_inference)

    depth_world_size = 6
    depth_chunk_size = 15

    def token_to_idx(token_idx: int) -> int:
        return token_idx * num_appearances

    procs: List[mp.Process] = []

    ctx = mp.get_context("spawn")

    for rank in range(depth_world_size):
        start_token = rank * depth_chunk_size
        end_token = min(start_token + depth_chunk_size, total_tokens)
        start_idx = token_to_idx(start_token)
        end_idx = token_to_idx(end_token)

        if start_idx >= end_idx:
            print(f"[DepthEstimation] rank={rank} empty shard, skip.", flush=True)
            continue

        device_index = rank  # local index within visible GPUs
        p = ctx.Process(
            target=_depth_worker,
            args=(
                rank,
                device_index,
                dataset,
                start_idx,
                end_idx,
                depth_model_dir,
                process_res,
                max_items,
                view_names,
                out_root,
                use_extrinsics,
                only_F0,
            ),
        )
        p.start()
        procs.append(p)
        print(
            f"[DepthEstimation] started worker rank={rank} pid={p.pid} device_index={device_index} "
            f"idx_range=[{start_idx},{end_idx})",
            flush=True,
        )

    for p in procs:
        p.join()

    print(f"[DepthEstimation] Done. world_size={depth_world_size}, shards_started={len(procs)}", flush=True)


if __name__ == "__main__":
    main()
