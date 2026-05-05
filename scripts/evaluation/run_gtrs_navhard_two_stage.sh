#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# GTRS Agent NavHard Two-Stage PDM Score Evaluation Script
# This script evaluates GTRS agent on navhard_two_stage dataset using two-stage PDM scoring

# Set environment variables

# Dataset configuration
TRAIN_TEST_SPLIT=navhard_two_stage
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navhard_two_stage_metric_cache/

# GTRS specific configuration
CHECKPOINT_PATH=${CONSTANT_EYE_GTRS_CKPT}

# NavHard Two-Stage specific paths
SYNTHETIC_SENSOR_PATH=$OPENSCENE_DATA_ROOT/navhard_two_stage/sensor_blobs
SYNTHETIC_SCENES_PATH=$OPENSCENE_DATA_ROOT/navhard_two_stage/synthetic_scene_pickles

# Output directory
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/gtrs_navhard_two_stage_evaluation

# Create output directory if it doesn't exist
mkdir -p $OUTPUT_DIR

echo "=================================================="
echo "GTRS NavHard Two-Stage PDM Evaluation"
echo "=================================================="
echo "Dataset: $TRAIN_TEST_SPLIT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Synthetic Sensor Path: $SYNTHETIC_SENSOR_PATH"
echo "Synthetic Scenes Path: $SYNTHETIC_SCENES_PATH"
echo "Output: $OUTPUT_DIR"
echo "=================================================="

# Run the evaluation using the two-stage script
python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    train_test_split.scene_filter.max_scenes=10 \
    agent=gtrs_dense_vov \
    worker=single_machine_thread_pool \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    agent.config.vov_ckpt=${CONSTANT_EYE_VOV_CKPT} \
    experiment_name=gtrs_navhard_two_stage_evaluation \
    metric_cache_path=$CACHE_PATH \
    synthetic_sensor_path=$SYNTHETIC_SENSOR_PATH \
    synthetic_scenes_path=$SYNTHETIC_SCENES_PATH \
    output_dir=$OUTPUT_DIR \
    verbose=true

# echo "NavHard Two-Stage evaluation completed. Results saved to: $OUTPUT_DIR"
