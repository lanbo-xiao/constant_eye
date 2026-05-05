#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# GTRS Agent NavHard Two-Stage PDM Score Evaluation Script
# This script evaluates GTRS agent on navhard_two_stage dataset using two-stage PDM scoring

# Set environment variables

# Dataset configuration
TRAIN_TEST_SPLIT=navhard_two_stage
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navhard_two_stage_metric_cache/

# Transfuser Dino specific configuration
CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/transfuser_dino_old/dim256_layer3_adapter4_cnn_11_24.ckpt

# Output directory
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/transfuser_dino_navhard_evaluation_adapter4_cnn
EXPERIMENT_NAME=transfuser_dino_navhard_evaluation_adapter4_cnn

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

AGENT=transfuser_dino_agent

echo "Dataset: $TRAIN_TEST_SPLIT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Output: $OUTPUT_DIR"

# Run the evaluation using the two-stage script
python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_two_stage_gpu.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=$AGENT \
    agent.config.load_dino=True \
    agent.config.use_cnn=True \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    worker=single_machine_thread_pool \
    experiment_name=$EXPERIMENT_NAME \
    metric_cache_path=$CACHE_PATH \
    output_dir=$OUTPUT_DIR \
    verbose=true
