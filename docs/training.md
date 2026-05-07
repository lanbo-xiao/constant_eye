# Training

Training follows NAVSIM's Hydra-based workflow. The release uses one generic
training wrapper for standard baseline/DINO training and an explicit DR mode:

```bash
bash scripts/training/run_train.sh
```

The wrapper calls `navsim/planning/script/run_training.py` by default and lets
users override agent, split, cache, checkpoint, trainer settings, and extra
Hydra arguments from the shell.

## Baseline And DINO Examples

TransFuser / LTF baseline:

```bash
AGENT=transfuser_agent \
EXPERIMENT_NAME=training_transfuser_baseline \
CACHE_PATH=/path/to/navtrain_cache \
EXTRA_ARGS="agent.config.latent=true" \
bash scripts/training/run_train.sh
```

TransFuser-DINO:

```bash
AGENT=transfuser_dino_agent \
EXPERIMENT_NAME=training_transfuser_dino \
CACHE_PATH=/path/to/navtrain_dino_cache \
EXTRA_ARGS="agent.config.load_dino=true agent.config.use_cnn=true" \
bash scripts/training/run_train.sh
```

DiffusionDrive-DINO:

```bash
AGENT=diffusiondrive_dino_agent \
TRAIN_SCRIPT=run_training_chunk.py \
CHECKPOINT_PATH=/path/to/diffusiondrive_init.pth \
EXPERIMENT_NAME=training_diffusiondrive_dino \
CACHE_PATH=/path/to/navtrain_dino_cache \
bash scripts/training/run_train.sh
```

GTRS-DINO:

```bash
AGENT=gtrs_dense_dino \
EXPERIMENT_NAME=training_gtrs_dino \
CACHE_PATH=/path/to/navtrain_dino_cache \
bash scripts/training/run_train.sh
```

The non-DINO GTRS baseline can be run with `AGENT=gtrs_dense_vov` and the same
wrapper.

## Common Overrides

```bash
TRAIN_TEST_SPLIT=navtrain
TRAIN_CONFIG=competition_training
MAX_EPOCHS=100
BATCH_SIZE=64
LEARNING_RATE=3e-4
SEED=82
PRECISION=bf16-mixed
USE_CACHE_WITHOUT_DATASET=true
FORCE_CACHE_COMPUTATION=false
```

Use `EXTRA_ARGS` for model-specific Hydra fields, for example:

```bash
EXTRA_ARGS="agent.config.freeze_dino=true trainer.params.num_nodes=1"
```

## Optional DR Appearance Training

The default baseline and DINO training examples above do not train on NAVDream
appearances. For DR-specific experiments that intentionally train on selected
NAVDream appearance subsets, first build a NAVDream appearance feature cache:

```bash
AGENT=transfuser_dino_agent \
TRAIN_TEST_SPLIT=navdream \
CACHE_PATH=/path/to/navdream_cache \
EXTRA_ARGS="agent.config.load_dino=true agent.config.use_cnn=true" \
bash scripts/training/run_navdream_cache.sh
```

Then opt into DR training with `TRAIN_MODE=dr`:

```bash
TRAIN_MODE=dr \
AGENT=transfuser_dino_agent \
CACHE_PATH=/path/to/navdream_cache \
EXPERIMENT_NAME=dr_training_transfuser_dino \
DR_TRAIN_APPEARANCES="original,carla_toy_like,dawn_sunrise,heavy_snow,light_dust,motion_blur" \
EXTRA_ARGS="agent.config.load_dino=true agent.config.use_cnn=true" \
bash scripts/training/run_train.sh
```

`TRAIN_MODE=dr` switches the backend to
`navsim/planning/script/run_training_navdream_appearance.py`, uses
`train_val_test_splits=navdream_train_val_test_log_split` by default, and
requires `USE_CACHE_WITHOUT_DATASET=true`. The DR appearance subset can also be
set with a Hydra override, for example:

```bash
EXTRA_ARGS="+train_appearance_names=[original,heavy_rain,heavy_snow]"
```

This mode is intentionally separate so reviewers can distinguish NAVSIM-only
baseline/DINO training from NAVDream-trained DR variants.

## Feature Caches

Standard NAVSIM feature caches:

```bash
AGENT=transfuser_agent \
TRAIN_TEST_SPLIT=navtrain \
CACHE_PATH=/path/to/navtrain_cache \
bash scripts/training/run_dataset_cache.sh
```

NAVDream appearance caches:

```bash
AGENT=transfuser_agent \
TRAIN_TEST_SPLIT=navdream \
CACHE_PATH=/path/to/navdream_cache \
EXTRA_ARGS="agent.config.latent=true agent.config.normalization=true" \
bash scripts/training/run_navdream_cache.sh
```
