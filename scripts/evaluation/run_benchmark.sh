#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-benchmark}"
AGENT="${AGENT:-transfuser_dino_agent}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${CONSTANT_EYE_MODEL_ROOT}/transfuser_dino.ckpt}"
OUTPUT_DIR="${OUTPUT_DIR:-${NAVSIM_EXP_ROOT}/benchmark/${AGENT}}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-${AGENT}_benchmark}"
CACHE_PATH="${CACHE_PATH:-${NAVSIM_METRIC_CACHE_ROOT}/navtest_metric_cache}"
BATCH_SIZE="${BATCH_SIZE:-32}"

mkdir -p "${OUTPUT_DIR}"

echo "Dataset: ${TRAIN_TEST_SPLIT}"
echo "Agent: ${AGENT}"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "Output: ${OUTPUT_DIR}"

python "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_benchmark_gpu.py" \
  train_test_split="${TRAIN_TEST_SPLIT}" \
  agent="${AGENT}" \
  agent.checkpoint_path="${CHECKPOINT_PATH}" \
  dataloader.params.batch_size="${BATCH_SIZE}" \
  experiment_name="${EXPERIMENT_NAME}" \
  metric_cache_path="${CACHE_PATH}" \
  output_dir="${OUTPUT_DIR}" \
  verbose=true
