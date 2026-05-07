# The Constant Eye

Code for **The Constant Eye: Benchmarking and Bridging Appearance Robustness in Autonomous Driving**.

This repository keeps the upstream NAVSIM devkit structure and adds the pieces
needed for our appearance-robustness study:

- NAVDream, a paired appearance benchmark derived from NAVSIM source scenes.
- DINO-enabled planner variants for TransFuser, DiffusionDrive, and GTRS-style scoring.
- Training and evaluation entry points for NAVSIM and NAVDream splits.

![NAVDream overview](assets/navdream_overview.svg)

## Quick Start

The code uses the same base environment as NAVSIM.

```bash
conda env create -f environment.yml
conda activate navsim
pip install -e .
```

Set the standard NAVSIM data paths before running training or evaluation:

```bash
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/path/to/navsim_workspace/dataset/maps"
export OPENSCENE_DATA_ROOT="/path/to/navsim_workspace/dataset"
export NAVSIM_EXP_ROOT="/path/to/navsim_workspace/exp"
export NAVSIM_TRAJPDM_ROOT="/path/to/navsim_workspace/dataset/traj_pdm_v2"
```

Most scripts source `scripts/env.sh`, which provides local defaults and lets
these variables be overridden by the shell.

## NAVDream Dataset

NAVDream images are distributed separately from code.

- Sample package: <https://kaggle.com/datasets/221beef1a336dde613013aac9029bf8b7aaa070c843f9b1473833f26f6c997eb>
- Full package: <https://kaggle.com/datasets/496785ebf93b76541c5f0db64f5cec0bd2007ed5678d3a54ae35d550d91e20b9>

After download, point `NAVDREAM_BENCHMARK_ROOT` to the package's `benchmark/`
directory:

```bash
export NAVDREAM_BENCHMARK_ROOT="/path/to/navdream/benchmark"
```

See `docs/navdream.md` for the dataset layout and
`tutorial/navdream_dataset_browser.ipynb` for a lightweight visual browser.

## Evaluation

NAVDream evaluation uses the NAVSIM scoring stack with appearance-replaced
camera inputs:

```bash
AGENT=transfuser_dino_agent \
CHECKPOINT_PATH=/path/to/checkpoint.ckpt \
bash scripts/evaluation/run_navdream.sh
```

Standard NAVSIM evaluation is split by protocol:

```bash
AGENT=transfuser_agent CHECKPOINT_PATH=/path/to/baseline.ckpt \
bash scripts/evaluation/run_navtest.sh

AGENT=transfuser_dino_agent CHECKPOINT_PATH=/path/to/dino.ckpt \
bash scripts/evaluation/run_navhard.sh
```

See `docs/evaluation.md` for baseline-vs-DINO examples, metric-cache
requirements, output files, and common overrides.

## Training

Training still follows NAVSIM/Hydra conventions. Reviewer-facing standard
training uses `scripts/training/run_train.sh`; optional DR appearance training
is an explicit `TRAIN_MODE=dr` mode of the same wrapper. Cache helpers are under
`scripts/training/`. Commands are documented in `docs/training.md` and indexed
in `docs/scripts.md`.

## Documentation

- `docs/install.md`: installation, data roots, and model assets.
- `docs/navdream.md`: NAVDream package layout and NAVSIM integration.
- `docs/evaluation.md`: NAVSIM and NAVDream evaluation entry points.
- `docs/training.md`: training entry points for the released agent variants.
- `docs/code_structure.md`: what was added on top of NAVSIM.
- `docs/scripts.md`: curated script index.
- `tutorial/README.md`: NAVDream browser and visualization utilities.
- `docs/cache.md`, `docs/agents.md`, `docs/splits.md`, `docs/metrics.md`: upstream NAVSIM references.

## Citation

```bibtex
@misc{anonymous2026constant_eye,
  title  = {The Constant Eye: Benchmarking and Bridging Appearance Robustness in Autonomous Driving},
  author = {Anonymous Authors},
  year   = {2026}
}
```

Please also cite NAVSIM, GTRS, DINOv3, and any upstream planners or datasets
used in your experiments.

## License

This repository follows the Apache License 2.0. It contains code derived from or
adapted around NAVSIM/GTRS components; upstream license headers are retained
where present.
