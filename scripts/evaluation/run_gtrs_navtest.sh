#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# GTRS Agent NavHard Two-Stage PDM Score Evaluation Script
# This script evaluates GTRS agent on navhard_two_stage dataset using two-stage PDM scoring

# Set environment variables

# Dataset configuration
TRAIN_TEST_SPLIT=navtest
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navtest_metric_cache/

# GTRS specific configuration
CHECKPOINT_PATH=${CONSTANT_EYE_GTRS_CKPT}

# Output directory
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/gtrs_navtest_evaluation

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR


echo "Dataset: $TRAIN_TEST_SPLIT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Output: $OUTPUT_DIR"

# Run the evaluation using the two-stage script
python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_one_stage_gpu.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=gtrs_dense_vov \
    worker=single_machine_thread_pool \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    agent.config.vov_ckpt=${CONSTANT_EYE_VOV_CKPT} \
    experiment_name=gtrs_navtest_evaluation \
    metric_cache_path=$CACHE_PATH \
    output_dir=$OUTPUT_DIR \
    verbose=true

# echo "NavHard Two-Stage evaluation completed. Results saved to: $OUTPUT_DIR"
LATEST_CSV=$(ls -t $OUTPUT_DIR/*.csv | head -n 1)

if [ -n "$LATEST_CSV" ]; then
    echo "Processing latest CSV file: $LATEST_CSV"
    python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/get_pdms_from_csv.py --csv_file "$LATEST_CSV"
else
    echo "No CSV files found in $OUTPUT_DIR"
fi
