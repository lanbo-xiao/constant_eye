#!/usr/bin/env bash

# Shared defaults for public scripts. Users can override every path before
# invoking a script, for example:
#   NAVSIM_EXP_ROOT=/path/to/exp bash scripts/evaluation/run_gtrs_navtest.sh

SCRIPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-$(cd "${SCRIPT_ROOT}/.." && pwd)}"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH:-}"

export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-data/navsim}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-outputs}"
export NAVSIM_TRAJPDM_ROOT="${NAVSIM_TRAJPDM_ROOT:-data/traj_pdm_v2}"
export NAVSIM_METRIC_CACHE_ROOT="${NAVSIM_METRIC_CACHE_ROOT:-data/metric_cache}"
export NAVSIM_CACHE_ROOT="${NAVSIM_CACHE_ROOT:-data/cache}"

export CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-models}"
export CONSTANT_EYE_MODEL_ROOT="${CONSTANT_EYE_MODEL_ROOT:-models}"
export CONSTANT_EYE_GTRS_CKPT="${CONSTANT_EYE_GTRS_CKPT:-${CONSTANT_EYE_MODEL_ROOT}/gtrs_dense_vov.ckpt}"
export CONSTANT_EYE_VOV_CKPT="${CONSTANT_EYE_VOV_CKPT:-${CONSTANT_EYE_MODEL_ROOT}/dd3d_det_final.pth}"

export DINO_REPO_PATH="${DINO_REPO_PATH:-models/dinov3}"
export DINO_WEIGHTS_PATH="${DINO_WEIGHTS_PATH:-models/dinov3_vith16plus_pretrain_lvd1689m.pth}"
export DINO_TRANSFORMERS_PATH="${DINO_TRANSFORMERS_PATH:-models/dinov3-vitb16-pretrain-lvd1689m}"
export DIFFUSIONDRIVE_PLAN_ANCHOR_PATH="${DIFFUSIONDRIVE_PLAN_ANCHOR_PATH:-models/kmeans_navsim_traj_20.npy}"
export RESNET34_TIMM_WEIGHTS_PATH="${RESNET34_TIMM_WEIGHTS_PATH:-models/resnet34_timm/pytorch_model.bin}"
export NERF_TRAJ_TEST_PATH="${NERF_TRAJ_TEST_PATH:-traj_final/8192.npy}"

export NAVDREAM_BENCHMARK_ROOT="${NAVDREAM_BENCHMARK_ROOT:-data/navdream/benchmark}"
export NAVDREAM_BENCHMARK_REVERSE_ROOT="${NAVDREAM_BENCHMARK_REVERSE_ROOT:-data/navdream/benchmark_reverse}"
