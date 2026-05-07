#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

AGENT="${AGENT:-transfuser_agent}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"
CACHE_PATH="${CACHE_PATH:-${NAVSIM_CACHE_ROOT}/${TRAIN_TEST_SPLIT}_${AGENT}_cache}"
FORCE_CACHE_COMPUTATION="${FORCE_CACHE_COMPUTATION:-true}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-cache_${TRAIN_TEST_SPLIT}_${AGENT}}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

args=(
  agent="${AGENT}"
  train_test_split="${TRAIN_TEST_SPLIT}"
  cache_path="${CACHE_PATH}"
  force_cache_computation="${FORCE_CACHE_COMPUTATION}"
  experiment_name="${EXPERIMENT_NAME}"
)

if [[ -n "${EXTRA_ARGS}" ]]; then
  read -r -a extra_args <<< "${EXTRA_ARGS}"
  args+=("${extra_args[@]}")
fi

python "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_dataset_caching.py" "${args[@]}"
