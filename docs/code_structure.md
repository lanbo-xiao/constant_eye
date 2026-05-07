# Code Structure

This repository preserves the NAVSIM devkit layout and adds Constant Eye /
NAVDream components inside the same structure.

## Upstream NAVSIM Structure

- `navsim/common/`: scene dataclasses, dataloaders, and shared utilities.
- `navsim/planning/`: training, scenario loading, metric caching, and PDM scoring.
- `navsim/traffic_agents_policies/`: two-stage traffic-agent policies.
- `download/`: upstream data download helpers.
- `docs/cache.md`, `docs/agents.md`, `docs/splits.md`, `docs/metrics.md`: upstream NAVSIM documentation.

## Added Or Extended Components

| Path | Purpose |
|---|---|
| `navsim/agents/transfuser_dino/` | TransFuser-style planner with a DINO visual interface. |
| `navsim/agents/diffusiondrive_dino/` | DiffusionDrive-style planner with a DINO visual interface. |
| `navsim/agents/gtrs_dense_dino/` | GTRS-style scorer with a DINO visual interface. |
| `navsim/planning/training/dataset.py` | Adds paired appearance loading for NAVDream while preserving NAVSIM scene metadata. |
| `navsim/planning/script/run_pdm_score_navdream_gpu.py` | Evaluates planners across NAVDream appearances and writes per-appearance scores. |
| `navsim/planning/script/run_navdream_dataset_caching.py` | Builds caches for NAVDream appearance inputs. |
| `navsim/planning/script/calculate_navdream_csv.py` | Adds per-appearance average rows to NAVDream score CSVs. |
| `navsim/planning/script/calculate_navdream_group_csv.py` | Optional DR helper for train/test appearance group averages. |
| `navsim/planning/script/run_training_navdream_appearance.py` | Optional DR training backend for selected NAVDream appearance subsets. |
| `scripts/evaluation/run_navdream.sh` | Reviewer-facing NAVDream evaluation entry point. |
| `scripts/evaluation/run_navtest.sh` | Reviewer-facing NAVSIM navtest evaluation entry point. |
| `scripts/evaluation/run_navhard.sh` | Reviewer-facing NAVSIM navhard evaluation entry point. |
| `scripts/training/run_train.sh` | Generic training entry point for baseline and DINO agents. |
| `scripts/training/run_navdream_cache.sh` | NAVDream appearance cache helper. |
| `scripts/env.sh` | Shared path defaults for public scripts. |
| `tutorial/navdream_dataset_browser.ipynb` | Lightweight visual browser for downloaded NAVDream images. |
| `tutorial/vis_navdream_pca.py` | DINO PCA visualization for one `log_name/token/camera` across appearances. |
| `tutorial/vis_navdream_tsne.py` | Patch-level DINO t-SNE visualization for one NAVDream token. |
| `tutorial/vis_navdream_attention_map.py` | Cross-attention map visualization for original or NAVDream appearance inputs. |

## Naming

Reviewer-facing scripts and NAVDream-specific backend files use `navdream`.
Generic uses of `benchmark`, such as the downloaded dataset package's
`benchmark/` directory, are kept when they describe a dataset layout rather
than an internal NAVDream code alias.
