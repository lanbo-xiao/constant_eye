#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Complete GTRS Agent PDM Score Evaluation Script
# This script provides comprehensive evaluation of GTRS agent on navtest dataset

set -e  # Exit on any error

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check if file/directory exists
check_path() {
    if [ -e "$1" ]; then
        print_success "Found: $1"
        return 0
    else
        print_error "Missing: $1"
        return 1
    fi
}

# Function to check environment variables
check_env() {
    if [ -n "${!1}" ]; then
        print_success "$1=${!1}"
        return 0
    else
        print_warning "$1 is not set"
        return 1
    fi
}

# Print header
echo "=================================================="
echo "GTRS Agent PDM Score Evaluation"
echo "=================================================="

# Set environment variables
print_status "Setting up environment..."

# Dataset configuration
TRAIN_TEST_SPLIT=navtest
CACHE_PATH=${NAVSIM_METRIC_CACHE_ROOT}/navtest_metric_cache/

# GTRS specific configuration
CHECKPOINT_PATH=${CONSTANT_EYE_GTRS_CKPT}
VOCAB_PATH=${NAVSIM_DEVKIT_ROOT}/traj_final/8192.npy
VOV_CKPT=${CONSTANT_EYE_VOV_CKPT}
PDM_GT_PATH=null

# Output directory
OUTPUT_DIR=${NAVSIM_EXP_ROOT}/outputs/gtrs_pdm_evaluation_$(date +%Y%m%d_%H%M%S)

print_status "Configuration:"
echo "  Dataset: $TRAIN_TEST_SPLIT"
echo "  Checkpoint: $CHECKPOINT_PATH"
echo "  Vocab: $VOCAB_PATH"
echo "  VOV Checkpoint: $VOV_CKPT"
echo "  PDM GT: $PDM_GT_PATH"
echo "  Output: $OUTPUT_DIR"

# Pre-flight checks
print_status "Running pre-flight checks..."

# Check required files
MISSING_FILES=0
check_path "$CACHE_PATH" || MISSING_FILES=$((MISSING_FILES + 1))
check_path "$CHECKPOINT_PATH" || MISSING_FILES=$((MISSING_FILES + 1))
check_path "$VOCAB_PATH" || MISSING_FILES=$((MISSING_FILES + 1))
check_path "$VOV_CKPT" || MISSING_FILES=$((MISSING_FILES + 1))
check_path "$PDM_GT_PATH" || MISSING_FILES=$((MISSING_FILES + 1))

# Check environment variables
check_env "OPENSCENE_DATA_ROOT"
check_env "NAVSIM_DEVKIT_ROOT"

if [ $MISSING_FILES -gt 0 ]; then
    print_error "Missing $MISSING_FILES required files. Please check the paths above."
    exit 1
fi

# Create output directory
print_status "Creating output directory..."
mkdir -p "$OUTPUT_DIR"
print_success "Output directory created: $OUTPUT_DIR"

# Test the configuration first
print_status "Testing configuration..."
python ${NAVSIM_DEVKIT_ROOT}/test_gtrs_pdm.py

if [ $? -ne 0 ]; then
    print_error "Configuration test failed. Please fix the issues before running evaluation."
    exit 1
fi

print_success "Configuration test passed!"

# Run the evaluation
print_status "Starting PDM evaluation..."
echo "This may take a while depending on the dataset size..."

python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_one_stage.py \
    train_test_split=$TRAIN_TEST_SPLIT \
    agent=gtrs_dense_vov_pdm \
    agent.checkpoint_path=$CHECKPOINT_PATH \
    experiment_name=gtrs_dense_vov_evaluation \
    metric_cache_path=$CACHE_PATH \
    output_dir=$OUTPUT_DIR \
    verbose=true

# Check if evaluation was successful
if [ $? -eq 0 ]; then
    print_success "Evaluation completed successfully!"
    print_success "Results saved to: $OUTPUT_DIR"
    
    # List the output files
    print_status "Output files:"
    ls -la "$OUTPUT_DIR"
    
    # Show the latest CSV file
    LATEST_CSV=$(ls -t "$OUTPUT_DIR"/*.csv 2>/dev/null | head -n1)
    if [ -n "$LATEST_CSV" ]; then
        print_status "Latest results file: $LATEST_CSV"
        print_status "Final score:"
        tail -n 1 "$LATEST_CSV" | cut -d',' -f1,2,3
    fi
else
    print_error "Evaluation failed!"
    exit 1
fi

echo "=================================================="
echo "Evaluation completed!"
echo "=================================================="
