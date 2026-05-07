#!/usr/bin/env python3
"""PCA visualization for one NAVDream scene token across appearances."""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.decomposition import PCA
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize DINO patch features with PCA. Use either --image-dir or "
            "the NAVDream triplet --navdream-root/--log-name/--token."
        )
    )
    parser.add_argument("--image-dir", type=Path, default=None, help="Directory containing one token's appearance images.")
    parser.add_argument(
        "--navdream-root",
        type=Path,
        default=Path(os.environ.get("NAVDREAM_BENCHMARK_ROOT", "data/navdream/benchmark")),
        help="NAVDream root with layout <root>/<log_name>/<token>/<camera>/<appearance>.jpg.",
    )
    parser.add_argument("--log-name", type=str, default=None, help="NAVSIM log name for NAVDream layout.")
    parser.add_argument("--token", type=str, default=None, help="NAVSIM scene token for NAVDream layout.")
    parser.add_argument("--camera", type=str, default="F0", choices=["F0", "L0", "R0"], help="Camera view to visualize.")
    parser.add_argument("--output-dir", type=Path, default=Path("tutorial/outputs/pca"), help="Output directory.")
    parser.add_argument("--output-name", type=str, default="navdream_pca.png", help="Output filename.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap after sorting image paths.")
    parser.add_argument("--resize-height", type=int, default=512, help="Feature extraction image height.")
    parser.add_argument("--resize-width", type=int, default=1024, help="Feature extraction image width.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for feature extraction.")
    parser.add_argument("--patch-size", type=int, default=16, help="DINO patch size used to reshape patch tokens.")
    parser.add_argument("--dino-model", type=str, default="dinov3_vith16plus", help="torch.hub DINO model name.")
    parser.add_argument(
        "--dino-repo-path",
        type=Path,
        default=Path(os.environ.get("DINO_REPO_PATH", "models/dinov3")),
        help="Local DINO repository path. Override with DINO_REPO_PATH.",
    )
    parser.add_argument(
        "--dino-weights-path",
        type=Path,
        default=Path(os.environ.get("DINO_WEIGHTS_PATH", "models/dinov3_vith16plus_pretrain_lvd1689m.pth")),
        help="Local DINO checkpoint path. Override with DINO_WEIGHTS_PATH.",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sorted_image_paths(image_dir: Path, max_images: Optional[int]) -> List[Path]:
    paths = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if max_images is not None:
        paths = paths[:max_images]
    if not paths:
        raise FileNotFoundError(f"No images found under {image_dir}")
    return paths


def resolve_image_paths(args: argparse.Namespace) -> List[Path]:
    if args.image_dir is not None:
        return sorted_image_paths(args.image_dir, args.max_images)

    if args.log_name is None or args.token is None:
        raise ValueError("Provide --image-dir or both --log-name and --token for the NAVDream layout.")

    image_dir = args.navdream_root / args.log_name / args.token / args.camera
    return sorted_image_paths(image_dir, args.max_images)


def image_label(path: Path) -> str:
    return path.stem.replace("_", " ")


def build_transform(height: int, width: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((height, width)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_dino_backbone(args: argparse.Namespace) -> torch.nn.Module:
    repo = args.dino_repo_path
    weights = args.dino_weights_path
    if not repo.exists():
        raise FileNotFoundError(f"DINO repo not found: {repo}. Set --dino-repo-path or DINO_REPO_PATH.")
    if not weights.exists():
        raise FileNotFoundError(f"DINO weights not found: {weights}. Set --dino-weights-path or DINO_WEIGHTS_PATH.")

    backbone = torch.hub.load(str(repo), args.dino_model, source="local", weights=str(weights))
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False
    return backbone.to(args.device)


def extract_patch_features(
    backbone: torch.nn.Module,
    images: Sequence[Image.Image],
    transform: transforms.Compose,
    batch_size: int,
    device: str,
) -> np.ndarray:
    tensors = [transform(image) for image in images]
    outputs: List[np.ndarray] = []
    for start in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[start : start + batch_size]).to(device)
        with torch.no_grad():
            features = backbone.forward_features(batch)
            patch_tokens = features["x_norm_patchtokens"]
        outputs.append(patch_tokens.detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def infer_patch_grid(num_patches: int, height: int, width: int, patch_size: int) -> Tuple[int, int]:
    expected_h = height // patch_size
    expected_w = width // patch_size
    if expected_h * expected_w == num_patches:
        return expected_h, expected_w

    ratio = width / max(height, 1)
    h = max(1, int(round(math.sqrt(num_patches / ratio))))
    while h > 1 and num_patches % h != 0:
        h -= 1
    return h, num_patches // h


def normalize_pca(features: np.ndarray) -> np.ndarray:
    flat = features.reshape(-1, features.shape[-1])
    projected = PCA(n_components=3, random_state=0).fit_transform(flat)
    projected = projected.reshape(features.shape[0], features.shape[1], 3)
    low = projected.reshape(-1, 3).min(axis=0)
    high = projected.reshape(-1, 3).max(axis=0)
    projected = (projected - low) / (high - low + 1e-8)
    return projected.clip(0.0, 1.0)


def pca_to_images(pca_features: np.ndarray, grid_h: int, grid_w: int, out_h: int, out_w: int) -> List[np.ndarray]:
    pca_images: List[np.ndarray] = []
    for item in pca_features:
        image = item.reshape(grid_h, grid_w, 3)
        pil = Image.fromarray((image * 255).astype(np.uint8)).resize((out_w, out_h), Image.BILINEAR)
        pca_images.append(np.asarray(pil))
    return pca_images


def save_panel(
    original_images: Sequence[Image.Image],
    pca_images: Sequence[np.ndarray],
    labels: Sequence[str],
    output_path: Path,
) -> None:
    num_rows = len(original_images)
    fig, axes = plt.subplots(num_rows, 2, figsize=(10, max(2.8 * num_rows, 3.0)), squeeze=False)
    for idx, (image, pca_image, label) in enumerate(zip(original_images, pca_images, labels)):
        axes[idx, 0].imshow(image)
        axes[idx, 0].set_title(label, fontsize=10)
        axes[idx, 0].axis("off")
        axes[idx, 1].imshow(pca_image)
        axes[idx, 1].set_title("DINO PCA", fontsize=10)
        axes[idx, 1].axis("off")
    fig.tight_layout(pad=0.5)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    image_paths = resolve_image_paths(args)
    images = [Image.open(path).convert("RGB") for path in image_paths]
    labels = [image_label(path) for path in image_paths]

    backbone = load_dino_backbone(args)
    transform = build_transform(args.resize_height, args.resize_width)
    features = extract_patch_features(backbone, images, transform, args.batch_size, args.device)
    pca_features = normalize_pca(features)
    grid_h, grid_w = infer_patch_grid(features.shape[1], args.resize_height, args.resize_width, args.patch_size)
    pca_images = pca_to_images(pca_features, grid_h, grid_w, args.resize_height, args.resize_width)

    output_path = args.output_dir / args.output_name
    save_panel(images, pca_images, labels, output_path)
    print(f"Saved PCA visualization to {output_path}")


if __name__ == "__main__":
    main()
