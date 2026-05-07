#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navhard_two_stage}"
AGENT="${AGENT:-transfuser_agent}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
CACHE_PATH="${CACHE_PATH:-${NAVSIM_METRIC_CACHE_ROOT}/${TRAIN_TEST_SPLIT}_metric_cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${NAVSIM_EXP_ROOT}/${TRAIN_TEST_SPLIT}/${AGENT}}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-${AGENT}_${TRAIN_TEST_SPLIT}}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-3}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
RUN_SCRIPT="${RUN_SCRIPT:-${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_two_stage_gpu.py}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "${OUTPUT_DIR}"

echo "NAVSIM navhard_two_stage evaluation"
echo "Agent: ${AGENT}"
echo "Checkpoint: ${CHECKPOINT_PATH:-none}"
echo "Output: ${OUTPUT_DIR}"

args=(
  train_test_split="${TRAIN_TEST_SPLIT}"
  agent="${AGENT}"
  dataloader.params.batch_size="${BATCH_SIZE}"
  dataloader.params.num_workers="${NUM_WORKERS}"
  dataloader.params.prefetch_factor="${PREFETCH_FACTOR}"
  experiment_name="${EXPERIMENT_NAME}"
  metric_cache_path="${CACHE_PATH}"
  output_dir="${OUTPUT_DIR}"
  verbose=true
)

if [[ -n "${CHECKPOINT_PATH}" && "${CHECKPOINT_PATH}" != "null" ]]; then
  args+=(agent.checkpoint_path="${CHECKPOINT_PATH}")
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  read -r -a extra_args <<< "${EXTRA_ARGS}"
  args+=("${extra_args[@]}")
fi

python "${RUN_SCRIPT}" "${args[@]}"
