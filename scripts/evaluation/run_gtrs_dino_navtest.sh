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
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/gtrs_dense_dino/epoch_14_lr3e_4.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/gtrs_dense_dino/epoch_29_lr1e_4.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/gtrs_dense_dino/epoch_32_only_adapter.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/gtrs_dense_dino/epoch_32_second_stage_train_full.ckpt
CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/gtrs_dense_dino/epoch_47_from_scratch.ckpt

# Output directory
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/gtrs_dino_navtest_evaluation_from_scratch

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR


echo "Dataset: $TRAIN_TEST_SPLIT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Output: $OUTPUT_DIR"

# Run the evaluation using the two-stage script
python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_one_stage_gpu.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=gtrs_dense_dino \
    agent.pdm_gt_path=null \
    agent.config.load_dino=True \
    agent.config.vocab_path=${NAVSIM_DEVKIT_ROOT}/traj_final/8192.npy \
    agent.config.vocab_size=8192 \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    dataloader.params.batch_size=32 \
    dataloader.params.num_workers=6 \
    dataloader.params.prefetch_factor=2 \
    experiment_name=gtrs_dino_navtest_evaluation \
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
