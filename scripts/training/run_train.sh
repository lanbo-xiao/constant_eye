#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
TRAIN_CONFIG="${TRAIN_CONFIG:-default_training}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-3}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
PRECISION="${PRECISION:-bf16-mixed}"
SEED="${SEED:-0}"
LEARNING_RATE="${LEARNING_RATE:-}"
CHECK_VAL_EVERY_N_EPOCH="${CHECK_VAL_EVERY_N_EPOCH:-3}"
TRAIN_MODE="${TRAIN_MODE:-standard}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

AGENT="${AGENT:-transfuser_agent}"

if [[ "${TRAIN_MODE}" != "standard" && "${TRAIN_MODE}" != "dr" ]]; then
  echo "Unsupported TRAIN_MODE='${TRAIN_MODE}'. Use 'standard' or 'dr'." >&2
  exit 2
fi

if [[ "${TRAIN_MODE}" == "dr" ]]; then
  TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navdream}"
  TRAIN_SCRIPT="${TRAIN_SCRIPT:-run_training_navdream_appearance.py}"
  TRAIN_VAL_TEST_SPLITS="${TRAIN_VAL_TEST_SPLITS:-navdream_train_val_test_log_split}"
  CACHE_PATH="${CACHE_PATH:-${NAVSIM_CACHE_ROOT}/navdream/${AGENT}}"
  EXPERIMENT_NAME="${EXPERIMENT_NAME:-dr_training_${AGENT}}"
  USE_CACHE_WITHOUT_DATASET="${USE_CACHE_WITHOUT_DATASET:-true}"
  FORCE_CACHE_COMPUTATION="${FORCE_CACHE_COMPUTATION:-false}"
else
  TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"
  TRAIN_SCRIPT="${TRAIN_SCRIPT:-run_training.py}"
  TRAIN_VAL_TEST_SPLITS="${TRAIN_VAL_TEST_SPLITS:-}"
  CACHE_PATH="${CACHE_PATH:-${NAVSIM_CACHE_ROOT}/${TRAIN_TEST_SPLIT}_${AGENT}_cache}"
  EXPERIMENT_NAME="${EXPERIMENT_NAME:-training_${AGENT}}"
  USE_CACHE_WITHOUT_DATASET="${USE_CACHE_WITHOUT_DATASET:-true}"
  FORCE_CACHE_COMPUTATION="${FORCE_CACHE_COMPUTATION:-false}"
fi

if [[ "${TRAIN_SCRIPT}" != /* ]]; then
  TRAIN_SCRIPT="${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/${TRAIN_SCRIPT}"
fi

args=(
  --config-name "${TRAIN_CONFIG}"
  agent="${AGENT}"
  train_test_split="${TRAIN_TEST_SPLIT}"
  cache_path="${CACHE_PATH}"
  experiment_name="${EXPERIMENT_NAME}"
  use_cache_without_dataset="${USE_CACHE_WITHOUT_DATASET}"
  force_cache_computation="${FORCE_CACHE_COMPUTATION}"
  trainer.params.max_epochs="${MAX_EPOCHS}"
  trainer.params.precision="${PRECISION}"
  trainer.params.check_val_every_n_epoch="${CHECK_VAL_EVERY_N_EPOCH}"
  dataloader.params.batch_size="${BATCH_SIZE}"
  dataloader.params.num_workers="${NUM_WORKERS}"
  dataloader.params.prefetch_factor="${PREFETCH_FACTOR}"
  seed="${SEED}"
)

if [[ -n "${CHECKPOINT_PATH}" && "${CHECKPOINT_PATH}" != "null" ]]; then
  args+=(agent.checkpoint_path="${CHECKPOINT_PATH}")
fi

if [[ -n "${LEARNING_RATE}" ]]; then
  args+=(agent.lr="${LEARNING_RATE}")
fi

if [[ -n "${TRAIN_VAL_TEST_SPLITS}" ]]; then
  args+=(train_val_test_splits="${TRAIN_VAL_TEST_SPLITS}")
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  read -r -a extra_args <<< "${EXTRA_ARGS}"
  args+=("${extra_args[@]}")
fi

echo "Training agent: ${AGENT}"
echo "Mode: ${TRAIN_MODE}"
echo "Split: ${TRAIN_TEST_SPLIT}"
echo "Cache: ${CACHE_PATH}"
echo "Experiment: ${EXPERIMENT_NAME}"
echo "Script: ${TRAIN_SCRIPT}"
if [[ "${TRAIN_MODE}" == "dr" ]]; then
  echo "DR appearances: ${DR_TRAIN_APPEARANCES:-default subset}"
fi

python "${TRAIN_SCRIPT}" "${args[@]}"
