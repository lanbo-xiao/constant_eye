#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Planner training script
# This script trains the configured planner using the dense training pipeline.

set -e  # Exit on any error


# Configuration
AGENT="transfuser_agent"
TRAIN_TEST_SPLIT=navtrain
CACHE_PATH=${NAVSIM_CACHE_ROOT}/navtrain_cache_only_image_pt

EXPERIMENT_NAME=training_ltf_agent
little_training=False
max_epochs=100
batch_size=32
seed=43
latent=True
learning_rate=3e-4
# agent.lr=${learning_rate} \

# CHECKPOINT_PATH=${CHECKPOINT_ROOT}/diffusiondrive/diffusiondrive_navsim_88p1_PDMS.pth
# agent_checkpoint_path=/ckpts/diffusiondrive_latent/epoch_status.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/diffusiondrive_latent/latent_diffusiondrive.ckpt


# dataloader.params.prefetch_factor=3 \
#CUDA_VISIBLE_DEVICES=0,1,2,3 

python navsim/planning/script/run_training_benchmark_test.py \
    agent=${AGENT} \
    agent.lr=${learning_rate} \
    agent.config.latent=${latent} \
    little_training=${little_training} \
    experiment_name=${EXPERIMENT_NAME} \
    train_test_split=${TRAIN_TEST_SPLIT} \
    cache_path=${CACHE_PATH} \
    train_val_test_splits=default_benchmark_train_val_test_log_split \
    use_cache_without_dataset=true \
    force_cache_computation=false \
    trainer.params.max_epochs=${max_epochs} \
    dataloader.params.batch_size=${batch_size} \
    seed=${seed} \
    dataloader.params.num_workers=3 \
    dataloader.params.prefetch_factor=2 \
    trainer.params.check_val_every_n_epoch=3 \
    trainer.params.precision=bf16-mixed \

python navsim/planning/script/run_training_appearance_benchmark.py \
    agent=${AGENT} \
    agent.lr=${learning_rate} \
    agent.config.latent=${latent} \
    little_training=${little_training} \
    experiment_name=${EXPERIMENT_NAME} \
    train_test_split=${TRAIN_TEST_SPLIT} \
    cache_path=${CACHE_PATH} \
    train_val_test_splits=appearance_benchmark_train_val_test_log_split \
    use_cache_without_dataset=true \
    force_cache_computation=false \
    trainer.params.max_epochs=${max_epochs} \
    dataloader.params.batch_size=${batch_size} \
    seed=${seed} \
    dataloader.params.num_workers=3 \
    dataloader.params.prefetch_factor=2 \
    trainer.params.check_val_every_n_epoch=3 \
    trainer.params.precision=bf16-mixed \

python navsim/planning/script/run_training.py \
    agent=${AGENT} \
    agent.lr=${learning_rate} \
    agent.config.latent=${latent} \
    little_training=${little_training} \
    experiment_name=${EXPERIMENT_NAME} \
    train_test_split=${TRAIN_TEST_SPLIT} \
    cache_path=${CACHE_PATH} \
    use_cache_without_dataset=true \
    force_cache_computation=false \
    trainer.params.max_epochs=${max_epochs} \
    dataloader.params.batch_size=${batch_size} \
    seed=${seed} \
    dataloader.params.num_workers=3 \
    dataloader.params.prefetch_factor=2 \
    trainer.params.check_val_every_n_epoch=3 \
    trainer.params.precision=bf16-mixed \
