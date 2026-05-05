#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Planner training script
# This script trains the configured planner using the dense training pipeline.

set -e  # Exit on any error


# Configuration
AGENT="transfuser_agent"
TRAIN_TEST_SPLIT=benchmark
CACHE_PATH=${NAVSIM_CACHE_ROOT}/cache_benchmark_image_training/

EXPERIMENT_NAME=ltf_benchmark_image_training
little_training=False
max_epochs=19
batch_size=32
seed=43
latent=True
# train_val_test_splits=appearance_benchmark_train_val_test_log_split
train_val_test_splits=default_benchmark_train_val_test_log_split

# CHECKPOINT_PATH=${CHECKPOINT_ROOT}/diffusiondrive/diffusiondrive_navsim_88p1_PDMS.pth
# agent_checkpoint_path=/ckpts/diffusiondrive_latent/epoch_status.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/diffusiondrive_latent/latent_diffusiondrive.ckpt

CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/ltf/epoch_bs64.ckpt

#CUDA_VISIBLE_DEVICES=0,1,2,3 
CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 python navsim/planning/script/run_training_appearance_benchmark.py \
    agent=${AGENT} \
    train_val_test_splits=${train_val_test_splits} \
    agent.config.latent=${latent} \
    little_training=${little_training} \
    agent.checkpoint_path=${CHECKPOINT_PATH} \
    experiment_name=${EXPERIMENT_NAME} \
    train_test_split=${TRAIN_TEST_SPLIT} \
    cache_path=${CACHE_PATH} \
    use_cache_without_dataset=true \
    force_cache_computation=false \
    trainer.params.max_epochs=${max_epochs} \
    dataloader.params.batch_size=${batch_size} \
    seed=${seed} \
    dataloader.params.num_workers=6 \
    dataloader.params.prefetch_factor=2 \
    trainer.params.check_val_every_n_epoch=3 \
    trainer.params.precision=bf16-mixed \
