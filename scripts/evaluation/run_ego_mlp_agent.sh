#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

CHECKPOINT=${NAVSIM_EXP_ROOT}/ckpts/MLP/ego_status_mlp_seed_0.ckpt
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navtest_metric_cache/


# TRAIN_TEST_SPLIT=navtest
# OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs_final/ego_mlp_agent_navtest/

# python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_one_stage_gpu.py \
# train_test_split=$TRAIN_TEST_SPLIT \
# agent=ego_status_mlp_agent \
# agent.checkpoint_path=$CHECKPOINT \
# experiment_name=ego_mlp_agent \
# metric_cache_path=$CACHE_PATH \
# output_dir=$OUTPUT_DIR

# TRAIN_TEST_SPLIT=benchmark_test
# OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs_final/ego_mlp_agent_benchmark_test/

# python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_benchmark_gpu_with_variance.py \
# train_test_split=$TRAIN_TEST_SPLIT \
# agent=ego_status_mlp_agent \
# agent.checkpoint_path=$CHECKPOINT \
# experiment_name=ego_mlp_agent \
# metric_cache_path=$CACHE_PATH \
# output_dir=$OUTPUT_DIR \
# verbose=true




TRAIN_TEST_SPLIT=navtest
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs_final/cv_agent_navtest/

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_one_stage_gpu.py \
train_test_split=$TRAIN_TEST_SPLIT \
agent=constant_velocity_agent \
experiment_name=constant_velocity_agent \
metric_cache_path=$CACHE_PATH \
output_dir=$OUTPUT_DIR

TRAIN_TEST_SPLIT=benchmark_test
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs_final/cv_agent_benchmark_test/

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score_one_stage_gpu.py \
train_test_split=$TRAIN_TEST_SPLIT \
agent=constant_velocity_agent \
experiment_name=constant_velocity_agent \
metric_cache_path=$CACHE_PATH \
output_dir=$OUTPUT_DIR \
verbose=true
