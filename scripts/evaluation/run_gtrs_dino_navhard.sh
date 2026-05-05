#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# GTRS Agent NavHard Two-Stage PDM Score Evaluation Script
# This script evaluates GTRS agent on navhard_two_stage dataset using two-stage PDM scoring

# Set environment variables

# Dataset configuration
TRAIN_TEST_SPLIT=navhard_two_stage
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navhard_two_stage_metric_cache/

# DiffusionDrive Latent specific configuration
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/gtrs_dense_dino/epoch_29_lr1e_4.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/gtrs_dense_dino/epoch_32_second_stage_train_full.ckpt
CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/gtrs_dense_dino/epoch_47_from_scratch.ckpt

# Output directory
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/gtrs_dino_navhard_evaluation_from_scratch

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

AGENT=gtrs_dense_dino

echo "Dataset: $TRAIN_TEST_SPLIT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Output: $OUTPUT_DIR"

# Run the evaluation using the two-stage script
python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_two_stage_gpu.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=$AGENT \
    agent.pdm_gt_path=null \
    agent.config.load_dino=True \
    agent.config.vocab_path=${NAVSIM_DEVKIT_ROOT}/traj_final/8192.npy \
    agent.config.vocab_size=8192 \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    worker=single_machine_thread_pool \
    experiment_name=gtrs_dino_navhard_evaluation \
    metric_cache_path=$CACHE_PATH \
    output_dir=$OUTPUT_DIR \
    verbose=true
