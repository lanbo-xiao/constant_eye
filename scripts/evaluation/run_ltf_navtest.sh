#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# GTRS Agent NavHard Two-Stage PDM Score Evaluation Script
# This script evaluates GTRS agent on navhard_two_stage dataset using two-stage PDM scoring

# Set environment variables

# Dataset configuration
TRAIN_TEST_SPLIT=navtest
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navtest_metric_cache/

# Transfuser specific configuration
CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/ltf/epoch_bs64.ckpt

# Output directory
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/my_ltf_navtest_evaluation

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

AGENT=transfuser_agent
latent=True

echo "Dataset: $TRAIN_TEST_SPLIT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Output: $OUTPUT_DIR"

#worker=single_machine_thread_pool \
# Run the evaluation using the two-stage script
CUDA_VISIBLE_DEVICES=1,2,3,4 python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_one_stage_gpu.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=$AGENT \
    agent.config.latent=$latent \
    agent.config.normalization=True \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    experiment_name=my_ltf_navtest_evaluation \
    metric_cache_path=$CACHE_PATH \
    output_dir=$OUTPUT_DIR \
    verbose=true

# Get the latest CSV file from the output directory
LATEST_CSV=$(ls -t $OUTPUT_DIR/*.csv | head -n 1)

if [ -n "$LATEST_CSV" ]; then
    echo "Processing latest CSV file: $LATEST_CSV"
    python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/get_pdms_from_csv.py --csv_file "$LATEST_CSV"
else
    echo "No CSV files found in $OUTPUT_DIR"
fi
