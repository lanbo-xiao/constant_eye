#!/usr/bin/env python3
"""t-SNE visualization for one NAVDream scene token across appearances."""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.manifold import TSNE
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
            "Patch-level DINO t-SNE for a fixed NAVDream token. Use either --image-dir or "
            "--navdream-root/--log-name/--token."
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
    parser.add_argument("--output-dir", type=Path, default=Path("tutorial/outputs/tsne"), help="Output directory.")
    parser.add_argument("--output-name", type=str, default="navdream_tsne.png", help="Output filename.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap after sorting image paths.")
    parser.add_argument("--resize-height", type=int, default=512, help="Feature extraction image height.")
    parser.add_argument("--resize-width", type=int, default=1024, help="Feature extraction image width.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for feature extraction.")
    parser.add_argument("--tokens-per-image", type=int, default=512, help="Patch tokens sampled from each appearance image.")
    parser.add_argument("--perplexity", type=float, default=30.0, help="t-SNE perplexity; automatically clipped if needed.")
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
    return path.stem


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


def sample_tokens(features: np.ndarray, tokens_per_image: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sampled_features: List[np.ndarray] = []
    sampled_labels: List[np.ndarray] = []
    for image_idx, image_features in enumerate(features):
        num_tokens = image_features.shape[0]
        sample_size = min(tokens_per_image, num_tokens)
        indices = rng.choice(num_tokens, size=sample_size, replace=False)
        sampled_features.append(image_features[indices])
        sampled_labels.append(np.full(sample_size, image_idx, dtype=np.int64))
    return np.concatenate(sampled_features, axis=0), np.concatenate(sampled_labels, axis=0)


def compute_tsne(features: np.ndarray, perplexity: float, seed: int) -> np.ndarray:
    if features.shape[0] < 4:
        raise ValueError("t-SNE needs at least four sampled tokens. Increase images or --tokens-per-image.")
    effective_perplexity = min(perplexity, max(2.0, float(features.shape[0] - 1) / 3.0))
    reducer = TSNE(
        n_components=2,
        perplexity=effective_perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    )
    return reducer.fit_transform(features)


def save_scatter(embedding: np.ndarray, labels: np.ndarray, appearance_names: Sequence[str], output_path: Path) -> None:
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(9, 7))
    for idx, name in enumerate(appearance_names):
        mask = labels == idx
        if not np.any(mask):
            continue
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=5,
            alpha=0.65,
            color=cmap(idx % 20),
            label=name,
            linewidths=0,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("DINO patch t-SNE across NAVDream appearances")
    ax.legend(markerscale=3, fontsize=8, frameon=False, loc="best")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    image_paths = resolve_image_paths(args)
    images = [Image.open(path).convert("RGB") for path in image_paths]
    appearance_names = [image_label(path) for path in image_paths]

    backbone = load_dino_backbone(args)
    transform = build_transform(args.resize_height, args.resize_width)
    features = extract_patch_features(backbone, images, transform, args.batch_size, args.device)
    sampled_features, labels = sample_tokens(features, args.tokens_per_image, args.seed)
    embedding = compute_tsne(sampled_features, args.perplexity, args.seed)

    output_path = args.output_dir / args.output_name
    save_scatter(embedding, labels, appearance_names, output_path)
    print(f"Saved t-SNE visualization to {output_path}")


if __name__ == "__main__":
    main()
