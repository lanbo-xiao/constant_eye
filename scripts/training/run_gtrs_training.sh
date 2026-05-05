#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Planner training script
# This script trains the configured planner using the dense training pipeline.

set -e  # Exit on any error


# Configuration
AGENT="gtrs_dense_vov"
TRAIN_TEST_SPLIT=navtrain
CACHE_PATH=${NAVSIM_CACHE_ROOT}/navtrain_cache_only_image_pt
train_config="competition_training" # this config uses the entire navtrain dataset for training

EXPERIMENT_NAME=training_gtrs_dense_vov
CKPT_PATH=ckpts_benchmark/gtrs_navtrain
max_epochs=50
batch_size=32
seed=90
learning_rate=1e-4

# checkpoint from agent as initial checkpoint
# CHECKPOINT_PATH=${CONSTANT_EYE_GTRS_CKPT}
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/gtrs_dense_dino/epoch_32_only_adapter.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/gtrs_dense_dino/epoch_20_1e4_trainall.ckpt
# agent.checkpoint_path=${CHECKPOINT_PATH} \

python navsim/planning/script/run_training.py \
    --config-name ${train_config} \
    agent=${AGENT} \
    agent.pdm_gt_path=${NAVSIM_TRAJPDM_ROOT}/ori/navtrain_16384.pkl \
    agent.lr=${learning_rate} \
    agent.config.ckpt_path=${CKPT_PATH} \
    agent.config.vocab_path=${NAVSIM_DEVKIT_ROOT}/traj_final/16384.npy \
    agent.config.vocab_size=16384 \
    agent.config.camera_width=1024 \
    agent.config.camera_height=256 \
    agent.config.img_vert_anchors=8 \
    agent.config.img_horz_anchors=32 \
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
