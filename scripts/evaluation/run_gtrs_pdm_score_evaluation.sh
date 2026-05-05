#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# GTRS Agent PDM Score Evaluation Script
# This script evaluates GTRS agent on navtest dataset using PDM scoring

# Set environment variables
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-data/navsim}"

# Dataset configuration
TRAIN_TEST_SPLIT=navtest
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navtest_metric_cache/

# GTRS specific configuration
CHECKPOINT_PATH=${CONSTANT_EYE_GTRS_CKPT}

# Output directory
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/gtrs_pdm_evaluation

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

echo "Starting GTRS PDM Score Evaluation..."
echo "Dataset: $TRAIN_TEST_SPLIT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Output: $OUTPUT_DIR"

# Run the evaluation using the one-stage script
python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_one_stage.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=gtrs_dense_vov \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    agent.config.vov_ckpt=${CONSTANT_EYE_VOV_CKPT} \
    experiment_name=gtrs_dense_vov_evaluation \
    metric_cache_path=$CACHE_PATH \
    output_dir=$OUTPUT_DIR \
    verbose=true

echo "Evaluation completed. Results saved to: $OUTPUT_DIR"
