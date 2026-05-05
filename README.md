# The Constant Eye

Official code repository for:

**The Constant Eye: Benchmarking and Bridging Appearance Robustness in Autonomous Driving**

![NAVDream overview](assets/navdream_overview.svg)

This repository contains the code used to study appearance robustness in end-to-end autonomous-driving planners. It builds on NAVSIM/GTRS-style planning infrastructure and adds the components needed for the paper:

- `navdream`: a paired appearance-robustness benchmark built from NAVSIM source scenes.
- Constant Eye planners: frozen-DINO visual interfaces for regression-, diffusion-, and scoring-based planners.
- Evaluation scripts for original NAVSIM splits and appearance-shifted benchmark splits.
- A lightweight dataset browser for inspecting paired NAVDream camera views.

The repository does **not** include NAVSIM/nuPlan data, generated benchmark images, model checkpoints, or local experiment outputs. Those assets must be downloaded or generated separately following the official setup.

## Data and Model Assets

Generated NAVDream benchmark images, NAVSIM/nuPlan source data, model
checkpoints, and large pretrained visual-backbone weights are distributed
separately from this code repository.

Two NAVDream dataset packages are planned:

- Sample package: <https://kaggle.com/datasets/221beef1a336dde613013aac9029bf8b7aaa070c843f9b1473833f26f6c997eb>
- Full package: upload in progress; the final URL will be added when available.

Both packages use the same structure. The dataset root contains `README.md`,
`dataset-metadata.json`, `dataset_manifest.csv`, and a `benchmark/` directory.
Set `NAVDREAM_BENCHMARK_ROOT` to the downloaded `benchmark/` directory before
running appearance-shifted evaluations. See `docs/datasets.md` for details and
`tutorial/navdream_dataset_browser.ipynb` for a minimal three-view browser that
does not require NAVSIM.

## Repository Layout

```text
.
├── navsim/                  # NAVSIM-derived devkit, planners, training, and evaluation code
├── scripts/                 # Shell entry points for training, evaluation, and NAVSIM submission export
├── tutorial/                # Lightweight NAVDream dataset browser
├── docs/                    # Installation, data, training, evaluation, and release notes
├── download/                # Dataset download helpers inherited from NAVSIM/GTRS
├── gtrs_config/             # Runtime config for the standalone FIFO demo runner
├── traj_final/              # Small trajectory vocabulary assets used by scorer configs
└── assets/                  # README figures and lightweight diagrams
```

## Installation

Create the environment and install this repository in editable mode:

```bash
git clone <YOUR_GITHUB_URL>/constant-eye.git
cd constant-eye

conda env create -f environment.yml
conda activate constant-eye
pip install --upgrade "diffusers[torch]"
pip install -e .
```

The code expects Python 3.9 and a CUDA-capable PyTorch installation for training/evaluation.

## Required Environment Variables

Set these paths before running training or evaluation:

```bash
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/path/to/navsim_workspace/dataset/maps"
export NAVSIM_EXP_ROOT="/path/to/navsim_workspace/exp"
export NAVSIM_DEVKIT_ROOT="/path/to/constant-eye"
export OPENSCENE_DATA_ROOT="/path/to/navsim_workspace/dataset"
export NAVSIM_TRAJPDM_ROOT="/path/to/navsim_workspace/dataset/traj_pdm_v2"

# Constant Eye / DINO assets
export DINO_REPO_PATH="/path/to/dinov3"
export DINO_WEIGHTS_PATH="/path/to/dinov3_vith16plus_pretrain_lvd1689m.pth"
export DINO_TRANSFORMERS_PATH="/path/to/dinov3-vitb16-pretrain-lvd1689m"

# Optional benchmark appearance images
export NAVDREAM_BENCHMARK_ROOT="/path/to/navdream/benchmark"
```

`docs/install.md` describes the expected data layout inherited from NAVSIM/GTRS.
`docs/datasets.md` describes the NAVDream benchmark package and sample download.

## Running Evaluations

The evaluation scripts are under `scripts/evaluation/`. Typical usage is:

```bash
cd "$NAVSIM_DEVKIT_ROOT"

bash scripts/evaluation/run_gtrs_navtest.sh
bash scripts/evaluation/run_gtrs_dino_navtest.sh
bash scripts/evaluation/run_diffusiondrive_dino_navtest.sh
```

Most scripts assume that metric caches, checkpoints, and data roots are already prepared. Prefer setting paths through environment variables or Hydra overrides rather than editing source files.

For NAVDream appearance-shifted evaluation, set `NAVDREAM_BENCHMARK_ROOT` and
run:

```bash
bash scripts/evaluation/run_benchmark.sh
```

Override `AGENT`, `CHECKPOINT_PATH`, `OUTPUT_DIR`, and `BATCH_SIZE` as needed.

## Training

Training scripts are under `scripts/training/`. The original GTRS/NAVSIM multi-node scripts are preserved, while Constant Eye variants use DINO-enabled agent configs such as:

- `navsim/planning/script/config/common/agent/transfuser_dino_agent.yaml`
- `navsim/planning/script/config/common/agent/diffusiondrive_dino_agent.yaml`
- `navsim/planning/script/config/common/agent/gtrs_dense_dino.yaml`

See `docs/gtrs_training.md` for the inherited GTRS training flow.

## Pretrained Models

Pretrained checkpoints are not stored in this GitHub repository. Place
checkpoints under `models/` or another local directory and pass their paths via
the environment variables documented in `docs/install.md`, for example
`CONSTANT_EYE_GTRS_CKPT`, `DINO_WEIGHTS_PATH`, and `DINO_TRANSFORMERS_PATH`.

## Code Completeness

This release follows the main practical recommendations from the Papers With
Code research-code checklist: dependencies are specified in `environment.yml`
and `requirements.txt`; training scripts are under `scripts/training/`;
evaluation scripts are under `scripts/evaluation/`; model and dataset assets
are documented separately; and README commands are provided for the main usage
paths.

## Dataset Browser

The `tutorial/` directory intentionally stays small in the public release. It
contains:

- `tutorial/navdream_dataset_browser.ipynb`: a minimal notebook that browses the
  `benchmark/` tree and returns `L0`, `F0`, and `R0` views for each
  `log_name/token`.

This notebook does not require the NAVSIM codebase and is intended as the first
entry point for inspecting the sample dataset.

## Citation

If you use this codebase, please cite the paper:

```bibtex
@misc{wang2026constant_eye,
  title  = {The Constant Eye: Benchmarking and Bridging Appearance Robustness in Autonomous Driving},
  author = {Anonymous Authors},
  year   = {2026}
}
```

Author names and permanent artifact URLs should be restored only in the
de-anonymized camera-ready or public release.

Please also cite NAVSIM, GTRS, DINOv3, and any upstream planners or datasets you use in your experiments.

## License and Attribution

This repository is released under the Apache License 2.0. It contains code derived from or adapted around NAVSIM/GTRS components. See `LICENSE`, `NOTICE.md`, and `THIRD_PARTY_LICENSES` for attribution details.
