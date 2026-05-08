# Installation and Data Setup

This repository follows the NAVSIM environment and data layout. It does not
bundle NAVSIM/nuPlan data, NAVDream images, model checkpoints, or pretrained
visual-backbone weights.

## 1. Clone and Install

```bash
git clone <REPOSITORY_URL> constant-eye
cd constant-eye

conda env create -f environment.yml
conda activate navsim
pip install -e .
```

The codebase expects Python 3.9 and a CUDA-capable PyTorch build for training
and GPU evaluation, matching the upstream NAVSIM setup.

## 2. Prepare NAVSIM / OpenScene Data

Download the NAVSIM/OpenScene logs, sensor blobs, and nuPlan maps following the upstream NAVSIM data instructions and licenses. The helper scripts in `download/` are preserved for convenience, but users should verify the current official dataset links before large downloads.

A typical local layout is:

```text
navsim_workspace/
├── constant-eye/
├── exp/
└── dataset/
    ├── maps/
    ├── navsim_logs/
    ├── sensor_blobs/
    └── traj_pdm_v2/
```

Set the required environment variables:

```bash
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/path/to/navsim_workspace/dataset/maps"
export NAVSIM_EXP_ROOT="/path/to/navsim_workspace/exp"
export NAVSIM_DEVKIT_ROOT="/path/to/navsim_workspace/constant-eye"
export OPENSCENE_DATA_ROOT="/path/to/navsim_workspace/dataset"
export NAVSIM_TRAJPDM_ROOT="/path/to/navsim_workspace/dataset/traj_pdm_v2"
```

## 3. Prepare Model Assets

The repository includes small trajectory vocabulary files under `traj_final/`. Larger model assets should be placed outside git and passed through environment variables:

```bash
export CONSTANT_EYE_MODEL_ROOT="/path/to/model_assets"
export CONSTANT_EYE_GTRS_CKPT="$CONSTANT_EYE_MODEL_ROOT/gtrs_dense_vov.ckpt"
export CONSTANT_EYE_VOV_CKPT="$CONSTANT_EYE_MODEL_ROOT/dd3d_det_final.pth"

export DINO_WEIGHTS_PATH="/path/to/dinov3_vith16plus_pretrain_lvd1689m.pth"
export DINO_TRANSFORMERS_PATH="/path/to/dinov3-vitb16-pretrain-lvd1689m"

export DIFFUSIONDRIVE_PLAN_ANCHOR_PATH="/path/to/kmeans_navsim_traj_20.npy"
export RESNET34_TIMM_WEIGHTS_PATH="/path/to/resnet34_timm/pytorch_model.bin"
export NERF_TRAJ_TEST_PATH="/path/to/traj_final/8192.npy"
```

If a script does not use a particular planner family, the corresponding checkpoint variable can be omitted.

## 4. Prepare NAVDream Appearance Data

For appearance-robustness evaluation, download a NAVDream dataset package and
point the NAVDream split configs to its `benchmark/` directory.

Available package:

- <https://www.kaggle.com/datasets/navdreambenchmark/navdream-benchmark>

The easiest download path is the KaggleHub helper:

```bash
pip install kagglehub
python download/download_navdream_kaggle.py --output-dir data/navdream
```

```bash
export NAVDREAM_BENCHMARK_ROOT="/path/to/navdream/benchmark"
```

The helper extracts a single downloaded zip archive automatically and prints the
detected benchmark directory.

The NAVDream configs under `navsim/planning/script/config/common/train_test_split/`
use this variable by default.

For a lightweight visual check of the downloaded NAVDream tree, open:

```text
tutorial/navdream_dataset_browser.ipynb
```

The notebook can browse one `log_name/token` at a time and display the `L0`,
`F0`, and `R0` camera views without importing NAVSIM.

Additional PCA, t-SNE, and attention-map helpers are listed in
`tutorial/README.md`.

## 5. Smoke Test

After installation, a minimal import check is:

```bash
python - <<'PY'
import navsim
print("navsim import ok")
PY
```

Evaluation and training entry points are under `scripts/evaluation/` and `scripts/training/`. Source `scripts/env.sh` or run the scripts directly; they derive `NAVSIM_DEVKIT_ROOT` from the repository location and allow all paths to be overridden by environment variables.
