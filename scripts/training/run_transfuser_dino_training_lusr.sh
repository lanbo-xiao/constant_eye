#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Planner training script
# This script trains the configured planner using the dense training pipeline.

set -e  # Exit on any error


# Configuration
AGENT="transfuser_dino_agent"
TRAIN_TEST_SPLIT=navtrain
CACHE_PATH=${NAVSIM_CACHE_ROOT}/navtrain_cache_only_image_pt/

# EXPERIMENT_NAME=training_transfuser_dino_agent_dim256_perception_adapter4_status_after
EXPERIMENT_NAME=training_transfuser_dino_agent_lusr
little_training=False
use_lusr=True
lusr_ckpt_path=${NAVSIM_EXP_ROOT}/LUSR/epoch_996_step_36889.ckpt
load_dino=False
ckpt_path=ckpts/transfuser_dino_lusr
use_qformer=False
use_cnn=False
max_epochs=100
batch_size=64
learning_rate=3e-4
seed=83

 
# checkpoint from transfuser agent as initial checkpoint
# CHECKPOINT_PATH=${CHECKPOINT_ROOT}/transfuser/ltf_seed_0.ckpt
# new checkpoint from dino
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/transfuser_dino_old/dim256_layer3_adapter4_cnn_status_11_30.ckpt
# agent.checkpoint_path=${CHECKPOINT_PATH} 
# agent.config.use_cnn=True \

python navsim/planning/script/run_training.py \
    agent=${AGENT} \
    agent.lr=${learning_rate} \
    agent.config.use_lusr=${use_lusr} \
    agent.config.lusr_ckpt_path=${lusr_ckpt_path} \
    agent.config.ckpt_path=${ckpt_path} \
    agent.config.use_qformer=${use_qformer} \
    agent.config.use_cnn=${use_cnn} \
    agent.config.T_max=${max_epochs} \
    little_training=${little_training} \
    experiment_name=${EXPERIMENT_NAME} \
    train_test_split=${TRAIN_TEST_SPLIT} \
    cache_path=${CACHE_PATH} \
    use_cache_without_dataset=true \
    force_cache_computation=false \
    trainer.params.max_epochs=${max_epochs} \
    dataloader.params.batch_size=${batch_size} \
    seed=${seed} \
    dataloader.params.num_workers=8 \
    dataloader.params.prefetch_factor=3 \
    trainer.params.check_val_every_n_epoch=3 \
    trainer.params.precision=bf16-mixed \
