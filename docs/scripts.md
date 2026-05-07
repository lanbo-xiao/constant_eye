# Script Index

The public shell scripts are thin wrappers around NAVSIM/Hydra entry points.
They keep the release interface small while still allowing baseline-vs-DINO
comparisons through environment-variable overrides.

## Shared Setup

| Script | Purpose |
|---|---|
| `scripts/env.sh` | Sets repository-local defaults for data, cache, model, and output paths. |

## Evaluation

| Script | Purpose |
|---|---|
| `scripts/evaluation/run_navdream.sh` | NAVDream appearance evaluation. |
| `scripts/evaluation/run_navtest.sh` | NAVSIM `navtest` one-stage evaluation. |
| `scripts/evaluation/run_navhard.sh` | NAVSIM `navhard_two_stage` evaluation. |
| `scripts/evaluation/run_metric_caching.sh` | Builds PDM metric caches for a selected split. |

## Training And Caching

| Script | Purpose |
|---|---|
| `scripts/training/run_train.sh` | Generic training entry point for baseline/DINO agents; `TRAIN_MODE=dr` enables optional DR appearance training. |
| `scripts/training/run_dataset_cache.sh` | Builds standard NAVSIM feature caches. |
| `scripts/training/run_navdream_cache.sh` | Builds NAVDream appearance feature caches. |

## Optional Submission Helpers

| Script | Purpose |
|---|---|
| `scripts/submission/run_cv_create_submission_pickle.sh` | Upstream NAVSIM submission template with identity fields left as placeholders. |
| `scripts/submission/run_cv_create_submission_pickle_warmup.sh` | Warmup variant of the same upstream submission template. |
