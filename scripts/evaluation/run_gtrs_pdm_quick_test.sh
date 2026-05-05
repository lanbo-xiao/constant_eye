#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Quick GTRS PDM Test Script
# This script runs a quick test of GTRS agent on a small subset of navtest

set -e

# Set environment variables
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-data/navsim}"

# Configuration
TRAIN_TEST_SPLIT=navtest
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navtest_metric_cache/
CHECKPOINT_PATH=${CONSTANT_EYE_GTRS_CKPT}
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/gtrs_pdm_quick_test

echo "=================================================="
echo "GTRS PDM Quick Test"
echo "=================================================="

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "Running quick PDM test..."
echo "This will test a small subset of the navtest dataset"

# Run evaluation
python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_one_stage.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=gtrs_dense_vov \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    agent.config.vov_ckpt=${CONSTANT_EYE_VOV_CKPT} \
    experiment_name=gtrs_quick_test \
    metric_cache_path=$CACHE_PATH \
    output_dir=$OUTPUT_DIR \
    verbose=true

echo "Quick test completed!"
echo "Results saved to: $OUTPUT_DIR"
