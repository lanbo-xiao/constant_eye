#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# GTRS Agent NavHard Two-Stage PDM Score Evaluation Script
# This script evaluates GTRS agent on navhard_two_stage dataset using two-stage PDM scoring

# Set environment variables

# Dataset configuration
TRAIN_TEST_SPLIT=benchmark_test
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navtest_metric_cache/

# my ltf spcific configuration 
AGENT=transfuser_agent
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts_benchmark/ltf/epoch_89_navtrain.ckpt
CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts_benchmark/ltf/epoch_89_benchmark_swap_appearance.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/ltf/epoch_bs64.ckpt
# OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/my_ltf_origin_benchmark_evaluation_test
# OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs_co_training/ltf_only_navtrain
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs_co_training/ltf_benchmark_swap_appearance
EXPERIMENT_NAME=my_ltf_benchmark_evaluation_test
# agent.config.latent=True \
# agent.config.normalization=True \

# transfuser Dino specific configuration
# AGENT=transfuser_dino_agent
# # CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/transfuser_dino_old/dim256_layer3_adapter4_cnn_11_24.ckpt
# # CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/transfuser_dino_old/dim256_layer3_adapter6_cnn_11_27_full.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/transfuser_dino_old/dim256_layer3_adapter4_cnn_11_24.ckpt
# OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/transfuser_dino_benchmark_test_evaluation
# EXPERIMENT_NAME=transfuser_dino_benchmark_test_evaluation_adapter4_cnn
# agent.config.use_cnn=True \
# agent.config.load_dino=True \
#agent.config.use_qformer=False \



# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

echo "Dataset: $TRAIN_TEST_SPLIT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Output: $OUTPUT_DIR"

# Run the evaluation using the two-stage script
# worker=single_machine_thread_pool \
python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_benchmark_gpu.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=$AGENT \
    agent.config.latent=True \
    agent.config.normalization=True \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    dataloader.params.batch_size=32 \
    dataloader.params.num_workers=3 \
    dataloader.params.prefetch_factor=2 \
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

