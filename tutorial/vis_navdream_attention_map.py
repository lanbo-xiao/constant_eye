#!/usr/bin/env python3
"""Cross-attention map visualization for NAVDream appearances."""
from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CAMERA_TO_ATTR = {"F0": "cam_f0", "L0": "cam_l0", "R0": "cam_r0"}
REQUIRED_NAVDREAM_CAMERAS = ("F0", "L0", "R0")


class AttentionCaptureWrapper(nn.Module):
    """Wrap MultiheadAttention and store pre-softmax cross-attention scores."""

    def __init__(self, original_module: nn.Module, layer_idx: int, storage: Dict[int, torch.Tensor]):
        super().__init__()
        self.original_module = original_module
        self.layer_idx = layer_idx
        self.storage = storage

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = True,
        attn_mask: Optional[torch.Tensor] = None,
        average_attn_weights: bool = False,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        output, attn_weights = self.original_module(
            query,
            key,
            value,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            attn_mask=attn_mask,
            average_attn_weights=average_attn_weights,
            **kwargs,
        )

        module = self.original_module
        embed_dim = module.embed_dim
        num_heads = module.num_heads
        head_dim = embed_dim // num_heads
        scale = head_dim**-0.5

        batch_first = getattr(module, "batch_first", False)
        if not batch_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)

        batch_size, tgt_len, _ = query.shape
        src_len = key.shape[1]

        if hasattr(module, "q_proj_weight") and module.q_proj_weight is not None:
            q_bias = module.in_proj_bias[:embed_dim] if module.in_proj_bias is not None else None
            k_bias = module.in_proj_bias[embed_dim : 2 * embed_dim] if module.in_proj_bias is not None else None
            q = torch.nn.functional.linear(query, module.q_proj_weight, q_bias)
            k = torch.nn.functional.linear(key, module.k_proj_weight, k_bias)
        else:
            q_weight = module.in_proj_weight[:embed_dim, :]
            k_weight = module.in_proj_weight[embed_dim : 2 * embed_dim, :]
            q_bias = module.in_proj_bias[:embed_dim] if module.in_proj_bias is not None else None
            k_bias = module.in_proj_bias[embed_dim : 2 * embed_dim] if module.in_proj_bias is not None else None
            q = torch.nn.functional.linear(query, q_weight, q_bias)
            k = torch.nn.functional.linear(key, k_weight, k_bias)

        q = q.view(batch_size, tgt_len, num_heads, head_dim).transpose(1, 2)
        k = k.view(batch_size, src_len, num_heads, head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else scores + attn_mask
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2).to(torch.bool), float("-inf"))

        self.storage[self.layer_idx] = scores.detach().cpu()
        return output, attn_weights


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize transformer cross-attention for a fixed NAVSIM scene token under original "
            "or NAVDream appearance images."
        )
    )
    parser.add_argument("--log-name", type=str, required=True, help="NAVSIM log name.")
    parser.add_argument("--token", type=str, required=True, help="NAVSIM scene token.")
    parser.add_argument("--appearance", type=str, default="original", help="NAVDream appearance name or 'original'.")
    parser.add_argument(
        "--camera",
        type=str,
        default="F0",
        choices=["F0", "L0", "R0"],
        help="Fallback raw camera when a stitched model image feature is unavailable.",
    )
    parser.add_argument(
        "--navdream-root",
        type=Path,
        default=Path(os.environ.get("NAVDREAM_BENCHMARK_ROOT", "data/navdream/benchmark")),
        help="NAVDream root with layout <root>/<log_name>/<token>/<camera>/<appearance>.jpg.",
    )
    parser.add_argument(
        "--navsim-log-path",
        type=Path,
        default=Path(os.environ.get("NAVSIM_LOG_ROOT", "data/navsim_logs/test")),
        help="NAVSIM log annotation path for the selected split.",
    )
    parser.add_argument(
        "--original-sensor-path",
        type=Path,
        default=Path(os.environ.get("NAVSIM_SENSOR_ROOT", "data/sensor_blobs/test")),
        help="NAVSIM sensor blob path for the selected split.",
    )
    parser.add_argument("--agent", type=str, default="transfuser_dino_agent", help="Hydra agent config name.")
    parser.add_argument("--checkpoint-path", type=Path, default=None, help="Optional agent checkpoint.")
    parser.add_argument("--train-test-split", type=str, default="navdream", help="Hydra train_test_split config.")
    parser.add_argument("--output-dir", type=Path, default=Path("tutorial/outputs/attention_maps"))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--query-index", type=int, default=None, help="Decoder query index. Defaults to selected_indices if present, else 0.")
    parser.add_argument("--layer", type=int, default=None, help="Only save this decoder layer.")
    parser.add_argument("--head", type=int, default=None, help="Only save this attention head. Defaults to head average.")
    parser.add_argument("--patch-size", type=int, default=16, help="Patch size used to infer the spatial grid.")
    parser.add_argument("--extra-override", action="append", default=[], help="Additional Hydra override, repeatable.")
    return parser.parse_args()


def hydra_compose(args: argparse.Namespace) -> Any:
    import hydra
    from hydra.core.global_hydra import GlobalHydra

    GlobalHydra.instance().clear()
    config_dir = REPO_ROOT / "navsim/planning/script/config/training"
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        overrides = [
            f"agent={args.agent}",
            f"train_test_split={args.train_test_split}",
            f"navsim_log_path={args.navsim_log_path}",
            f"original_sensor_path={args.original_sensor_path}",
            "dataloader.params.batch_size=1",
        ]
        if args.checkpoint_path is not None:
            overrides.append(f"agent.checkpoint_path={args.checkpoint_path}")
        if args.agent == "transfuser_dino_agent":
            overrides.extend(["agent.config.load_dino=True", "agent.config.use_cnn=True"])
        elif "dino" in args.agent:
            overrides.append("agent.config.load_dino=True")
        overrides.extend(args.extra_override)
        return hydra.compose(config_name="default_training", overrides=overrides)


def hydra_instantiate(config: Any) -> Any:
    from hydra.utils import instantiate

    return instantiate(config)


def get_torch_model(agent: Any) -> nn.Module:
    for attr in (
        "model",
        "_model",
        "_transfuser_model",
        "_transfuser_dino_model",
        "_diffusiondrive_model",
        "_diffusiondrive_dino_model",
        "_gtrs_model",
    ):
        model = getattr(agent, attr, None)
        if isinstance(model, nn.Module):
            return model
    raise RuntimeError("Could not find an accessible torch model on the instantiated agent.")


def find_decoder_layers(model: nn.Module) -> Optional[List[nn.Module]]:
    trajectory_head = getattr(model, "_trajectory_head", None)
    transformer = getattr(trajectory_head, "transformer", None) if trajectory_head is not None else None
    if isinstance(transformer, nn.TransformerDecoder) and hasattr(transformer, "layers"):
        return list(transformer.layers)

    decoder = getattr(model, "_tf_decoder", None)
    if decoder is not None and hasattr(decoder, "layers"):
        return list(decoder.layers)

    for module in model.modules():
        if isinstance(module, nn.TransformerDecoder) and hasattr(module, "layers"):
            return list(module.layers)
    return None


def register_attention_capture(model: nn.Module) -> Dict[int, torch.Tensor]:
    storage: Dict[int, torch.Tensor] = {}
    layers = find_decoder_layers(model)
    if not layers:
        raise RuntimeError("No transformer decoder layers with cross-attention were found.")
    for idx, layer in enumerate(layers):
        if hasattr(layer, "multihead_attn"):
            layer.multihead_attn = AttentionCaptureWrapper(layer.multihead_attn, idx, storage)
    return storage


def force_single_scene_filter(scene_filter: Any, log_name: str, token: str) -> Any:
    scene_filter.log_names = [log_name]
    scene_filter.tokens = [token]
    scene_filter.max_scenes = 1
    return scene_filter


def load_scene_loader(cfg: Any, args: argparse.Namespace, agent: Any) -> Any:
    from navsim.common.dataloader import SceneLoader

    scene_filter = force_single_scene_filter(hydra_instantiate(cfg.train_test_split.scene_filter), args.log_name, args.token)
    return SceneLoader(
        args.navsim_log_path,
        args.original_sensor_path,
        scene_filter,
        sensor_config=agent.get_sensor_config(),
    )


def apply_navdream_appearance(scene: Any, args: argparse.Namespace) -> Any:
    if args.appearance == "original":
        return scene

    scene_copy = copy.deepcopy(scene)
    frame_idx = scene.scene_metadata.num_history_frames - 1
    appearance_base = args.navdream_root / args.log_name / args.token
    for camera in REQUIRED_NAVDREAM_CAMERAS:
        image_path = appearance_base / camera / f"{args.appearance}.jpg"
        if not image_path.exists():
            raise FileNotFoundError(f"Missing NAVDream image: {image_path}")
        camera_attr = CAMERA_TO_ATTR[camera]
        getattr(scene_copy.frames[frame_idx].cameras, camera_attr).image = np.array(Image.open(image_path).convert("RGB"))
    return scene_copy


def compute_features(agent: Any, scene: Any, device: str) -> Dict[str, torch.Tensor]:
    agent_input = scene.get_agent_input()
    features: Dict[str, torch.Tensor] = {}
    for builder in agent.get_feature_builders():
        features.update(builder.compute_features(agent_input))
    return move_to_device(batchify(features), device)


def batchify(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.unsqueeze(0)
    if isinstance(value, dict):
        return {key: batchify(item) for key, item in value.items()}
    if isinstance(value, list):
        return [batchify(item) for item in value]
    if isinstance(value, tuple):
        return tuple(batchify(item) for item in value)
    return value


def move_to_device(value: Any, device: str) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def selected_query_index(predictions: Dict[str, torch.Tensor], requested: Optional[int]) -> int:
    if requested is not None:
        return requested
    selected = predictions.get("selected_indices")
    if isinstance(selected, torch.Tensor) and selected.numel() > 0:
        return int(selected.flatten()[0].detach().cpu().item())
    return 0


def overlay_image_from_features(features: Dict[str, Any], scene: Any, camera: str) -> Tuple[np.ndarray, str]:
    if "image" in features and isinstance(features["image"], torch.Tensor):
        image_tensor = features["image"][0].detach().cpu()
        if image_tensor.dim() == 3 and image_tensor.shape[0] == 3:
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=image_tensor.dtype).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], dtype=image_tensor.dtype).view(3, 1, 1)
            image = (image_tensor * std + mean).clamp(0.0, 1.0)
            image = (image.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
            return image, "stitched"

    frame_idx = scene.scene_metadata.num_history_frames - 1
    camera_obj = getattr(scene.frames[frame_idx].cameras, CAMERA_TO_ATTR[camera])
    return np.asarray(camera_obj.image).astype(np.uint8), camera


def infer_grid(src_len: int, config: Any, patch_size: int) -> Tuple[int, int, int]:
    camera_width = int(getattr(config, "camera_width", 1024))
    camera_height = int(getattr(config, "camera_height", 256))
    grid_h = max(1, camera_height // patch_size)
    grid_w = max(1, camera_width // patch_size)
    spatial_tokens = grid_h * grid_w
    if spatial_tokens <= src_len:
        return grid_h, grid_w, spatial_tokens

    grid_h = max(1, int(np.sqrt(src_len / 4.0)))
    while grid_h > 1 and src_len % grid_h != 0:
        grid_h -= 1
    grid_w = src_len // grid_h
    return grid_h, grid_w, src_len


def normalize_map(attn_map: np.ndarray) -> np.ndarray:
    attn_map = attn_map.astype(np.float32)
    return (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)


def save_attention_maps(
    storage: Dict[int, torch.Tensor],
    predictions: Dict[str, torch.Tensor],
    model_config: Any,
    features: Dict[str, Any],
    scene: Any,
    args: argparse.Namespace,
) -> None:
    query_idx = selected_query_index(predictions, args.query_index)
    base_image, overlay_name = overlay_image_from_features(features, scene, args.camera)
    out_dir = args.output_dir / args.agent / args.token / args.appearance / overlay_name
    out_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out_dir / "overlay_source.jpg"), cv2.cvtColor(base_image, cv2.COLOR_RGB2BGR))

    for layer_idx, weights in sorted(storage.items()):
        if args.layer is not None and layer_idx != args.layer:
            continue
        if weights.dim() == 3:
            weights = weights.unsqueeze(1)
        if weights.dim() != 4:
            continue

        scores = weights[0].float().softmax(dim=-1)
        head_indices: Iterable[Optional[int]]
        head_indices = [args.head] if args.head is not None else [None]
        for head_idx in head_indices:
            if head_idx is None:
                attn_vector = scores[:, query_idx, :].mean(dim=0)
                head_name = "mean"
            else:
                if head_idx < 0 or head_idx >= scores.shape[0]:
                    raise ValueError(f"Requested head {head_idx}, but layer {layer_idx} has {scores.shape[0]} heads.")
                attn_vector = scores[head_idx, query_idx, :]
                head_name = f"head_{head_idx}"

            grid_h, grid_w, spatial_tokens = infer_grid(attn_vector.shape[-1], model_config, args.patch_size)
            spatial = attn_vector[-spatial_tokens:].reshape(grid_h, grid_w).detach().cpu().numpy()
            heat = normalize_map(spatial)
            heat_resized = cv2.resize(heat, (base_image.shape[1], base_image.shape[0]))
            heat_color = cv2.applyColorMap((heat_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
            overlay = (0.55 * base_image.astype(np.float32) + 0.45 * heat_color.astype(np.float32)).clip(0, 255)

            filename = f"layer_{layer_idx}_{head_name}_query_{query_idx}.jpg"
            cv2.imwrite(str(out_dir / filename), cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR))
            plt.imsave(out_dir / f"layer_{layer_idx}_{head_name}_query_{query_idx}_raw.png", heat, cmap="jet")

    print(f"Saved attention maps to {out_dir}")


def main() -> None:
    args = parse_args()
    cfg = hydra_compose(args)
    agent = hydra_instantiate(cfg.agent)
    agent.initialize()
    agent.eval()

    model = get_torch_model(agent)
    model.to(args.device)
    model.eval()
    storage = register_attention_capture(model)

    scene_loader = load_scene_loader(cfg, args, agent)
    if args.token not in scene_loader.tokens:
        raise RuntimeError(f"Token {args.token} was not found in the configured NAVSIM logs.")
    scene = scene_loader.get_scene_from_token(args.token)
    scene = apply_navdream_appearance(scene, args)

    features = compute_features(agent, scene, args.device)
    storage.clear()
    with torch.no_grad():
        predictions = agent.forward(features)

    model_config = getattr(model, "_config", None) or getattr(agent, "_config", None) or SimpleNamespace()
    save_attention_maps(storage, predictions, model_config, features, scene, args)


if __name__ == "__main__":
    main()
