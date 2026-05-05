#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

AGENT="transfuser_agent"
TRAIN_TEST_SPLIT="benchmark"
CACHE_PATH="${NAVSIM_CACHE_ROOT}/only_benchmark_training_cache"

cd "${NAVSIM_DEVKIT_ROOT}"

python navsim/planning/script/run_benchmark_dataset_caching.py \
  agent=${AGENT} \
  agent.config.latent=True \
  agent.config.normalization=True \
  train_test_split=${TRAIN_TEST_SPLIT} \
  cache_path=${CACHE_PATH} \
  experiment_name=transfuser_dino_benchmark_image_training_caching_experiment

