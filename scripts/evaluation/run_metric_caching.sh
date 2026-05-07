#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navhard_two_stage}"
CACHE_PATH="${CACHE_PATH:-${NAVSIM_METRIC_CACHE_ROOT}/${TRAIN_TEST_SPLIT}_metric_cache}"
WORKER="${WORKER:-single_machine_thread_pool}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

args=(
  train_test_split="${TRAIN_TEST_SPLIT}"
  metric_cache_path="${CACHE_PATH}"
  worker="${WORKER}"
)

if [[ -n "${EXTRA_ARGS}" ]]; then
  read -r -a extra_args <<< "${EXTRA_ARGS}"
  args+=("${extra_args[@]}")
fi

python "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_metric_caching.py" "${args[@]}"
