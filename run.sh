#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

CUDA_ID="${1:-0}"
OUTPUT="${2:-outputs/constant_eye_demo}"
IS_TRAIN="${3:-false}"
IS_RL="${4:-false}"

export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-${REPO_ROOT}}"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH:-}"

CUDA_VISIBLE_DEVICES="${CUDA_ID}" python run_gtrs.py \
    cuda_id="${CUDA_ID}" \
    output="${OUTPUT}" \
    is_train="${IS_TRAIN}" \
    is_rl="${IS_RL}"
