# Evaluation

Evaluation follows the NAVSIM scoring stack. The release keeps separate entry
points for NAVDream, NAVSIM `navtest`, and NAVSIM `navhard_two_stage`.

## Prerequisites

Prepare:

- NAVSIM/OpenScene data and maps, as described in `docs/install.md`.
- Metric caches for the target split.
- Planner checkpoints.
- `NAVDREAM_BENCHMARK_ROOT` for NAVDream evaluation.

## NAVDream

NAVDream evaluation replaces camera inputs with paired appearance variants while
keeping NAVSIM metadata and metrics fixed:

```bash
AGENT=transfuser_dino_agent \
CHECKPOINT_PATH=/path/to/transfuser_dino.ckpt \
bash scripts/evaluation/run_navdream.sh
```

Common overrides:

```bash
TRAIN_TEST_SPLIT=navdream_test
AGENT=gtrs_dense_dino
CHECKPOINT_PATH=/path/to/checkpoint.ckpt
OUTPUT_DIR=/path/to/output_dir
BATCH_SIZE=16
CACHE_PATH=/path/to/navtest_metric_cache
EXTRA_ARGS="agent.config.load_dino=true"
```

Set `APPEND_AVERAGES=true` to append per-appearance averages with
`navsim/planning/script/calculate_navdream_csv.py`.

## NAVSIM Navtest

`navtest` uses the one-stage PDM scoring script:

```bash
AGENT=transfuser_agent \
CHECKPOINT_PATH=/path/to/baseline.ckpt \
EXPERIMENT_NAME=transfuser_navtest \
bash scripts/evaluation/run_navtest.sh
```

DINO counterpart:

```bash
AGENT=transfuser_dino_agent \
CHECKPOINT_PATH=/path/to/dino.ckpt \
EXPERIMENT_NAME=transfuser_dino_navtest \
EXTRA_ARGS="agent.config.load_dino=true agent.config.use_cnn=true" \
bash scripts/evaluation/run_navtest.sh
```

## NAVSIM Navhard

`navhard_two_stage` uses the two-stage GPU scoring script:

```bash
AGENT=transfuser_agent \
CHECKPOINT_PATH=/path/to/baseline.ckpt \
EXPERIMENT_NAME=transfuser_navhard \
bash scripts/evaluation/run_navhard.sh
```

DINO counterpart:

```bash
AGENT=transfuser_dino_agent \
CHECKPOINT_PATH=/path/to/dino.ckpt \
EXPERIMENT_NAME=transfuser_dino_navhard \
EXTRA_ARGS="agent.config.load_dino=true agent.config.use_cnn=true" \
bash scripts/evaluation/run_navhard.sh
```

## Baseline And DINO Agent Examples

Use the same scripts with different `AGENT` values:

| Comparison | Baseline agent | DINO agent |
|---|---|---|
| TransFuser / LTF | `transfuser_agent` | `transfuser_dino_agent` |
| DiffusionDrive | `diffusiondrive_agent` | `diffusiondrive_dino_agent` |
| GTRS | `gtrs_dense_vov` | `gtrs_dense_dino` |

Pass model-specific Hydra overrides through `EXTRA_ARGS`.

## Metric Cache

Metric caches are built per split:

```bash
TRAIN_TEST_SPLIT=navtest \
CACHE_PATH=/path/to/navtest_metric_cache \
bash scripts/evaluation/run_metric_caching.sh

TRAIN_TEST_SPLIT=navhard_two_stage \
CACHE_PATH=/path/to/navhard_two_stage_metric_cache \
bash scripts/evaluation/run_metric_caching.sh
```
