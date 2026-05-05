#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# GTRS Agent NavHard Two-Stage PDM Score Evaluation Script
# This script evaluates GTRS agent on navhard_two_stage dataset using two-stage PDM scoring

# Set environment variables

# Dataset configuration
TRAIN_TEST_SPLIT=benchmark_test
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navtest_metric_cache/

# Transfuser Dino specific configuration
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/transfuser_dino_old/dim256_layer3_adapter4_cnn_status_11_30_full.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts_e2e/transfuser_dino/epoch_59_e2e.ckpt
CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts_e2e/transfuser_dino/epoch_65_freeze_dino.ckpt

# Output directory
# OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/transfuser_dino_e2e_navtest_evaluation
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs_final/transfuser_dino_e2e_benchmark_freeze_dino
EXPERIMENT_NAME=transfuser_dino_e2e_benchmark_evaluation_freeze_dino

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

AGENT=transfuser_dino_agent

echo "Dataset: $TRAIN_TEST_SPLIT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Output: $OUTPUT_DIR"

# Run the evaluation using the two-stage script
python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_benchmark_gpu.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=$AGENT \
    agent.config.load_dino=True \
    agent.config.freeze_dino=True \
    agent.config.dino_load_method=transformers \
    agent.config.dino_embed_dim=768 \
    agent.config.use_qformer=False \
    agent.config.use_cnn=True \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    experiment_name=$EXPERIMENT_NAME \
    metric_cache_path=$CACHE_PATH \
    output_dir=$OUTPUT_DIR \
    verbose=true

# Get the latest CSV file from the output directory
LATEST_CSV=$(ls -t $OUTPUT_DIR/*.csv | head -n 1)

if [ -n "$LATEST_CSV" ]; then
    echo "Processing latest CSV file: $LATEST_CSV"
    python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/get_pdms_from_csv.py --csv_file "$LATEST_CSV"
    python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/calculate_benchmark_csv.py --csv_file "$LATEST_CSV"
else
    echo "No CSV files found in $OUTPUT_DIR"
fi




CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts_e2e/transfuser_dino/epoch_59_e2e.ckpt

# Output directory
# OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/transfuser_dino_e2e_navtest_evaluation
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs_final/transfuser_dino_e2e_benchmark_co_finetune
EXPERIMENT_NAME=transfuser_dino_e2e_benchmark_evaluation_co_finetune

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

AGENT=transfuser_dino_agent

echo "Dataset: $TRAIN_TEST_SPLIT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Output: $OUTPUT_DIR"

# Run the evaluation using the two-stage script
python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_benchmark_gpu.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=$AGENT \
    agent.config.load_dino=True \
    agent.config.freeze_dino=True \
    agent.config.dino_load_method=transformers \
    agent.config.dino_embed_dim=768 \
    agent.config.use_qformer=False \
    agent.config.use_cnn=True \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    experiment_name=$EXPERIMENT_NAME \
    metric_cache_path=$CACHE_PATH \
    output_dir=$OUTPUT_DIR \
    verbose=true

# Get the latest CSV file from the output directory
LATEST_CSV=$(ls -t $OUTPUT_DIR/*.csv | head -n 1)

if [ -n "$LATEST_CSV" ]; then
    echo "Processing latest CSV file: $LATEST_CSV"
    python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/get_pdms_from_csv.py --csv_file "$LATEST_CSV"
    python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/calculate_benchmark_csv.py --csv_file "$LATEST_CSV"
else
    echo "No CSV files found in $OUTPUT_DIR"
fi
