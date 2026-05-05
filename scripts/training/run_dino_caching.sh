#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

AGENT="transfuser_agent"
TRAIN_TEST_SPLIT="navtrain"
CACHE_PATH="${NAVSIM_CACHE_ROOT}/navtrain_image_cache/"
FORCE_CACHE="true"

echo "========================================="
echo "Image dataset cache"
echo "========================================="
echo "Agent: ${AGENT}"
echo "Dataset: ${TRAIN_TEST_SPLIT}"
echo "Cache path: ${CACHE_PATH}"
echo "Force recache: ${FORCE_CACHE}"
echo "========================================="

cd "${NAVSIM_DEVKIT_ROOT}"

python navsim/planning/script/run_dataset_caching.py \
  agent=${AGENT} \
  train_test_split=${TRAIN_TEST_SPLIT} \
  cache_path=${CACHE_PATH} \
  force_cache_computation=${FORCE_CACHE} \
  experiment_name=navtrain_image_cache

