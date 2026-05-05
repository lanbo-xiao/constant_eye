#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

# Planner training script
# This script trains the configured planner using the dense training pipeline.

set -e  # Exit on any error


# Configuration
AGENT="transfuser_dino_agent"
TRAIN_TEST_SPLIT=navtrain
EXPERIMENT_NAME=training_transfuser_dino_agent_e2e
max_epochs=100
batch_size=32
seed=43
learning_rate=3e-4
CACHE_PATH=${NAVSIM_CACHE_ROOT}/navtrain_cache_only_image_pt/


python navsim/planning/script/run_training.py \
    agent=${AGENT} \
    agent.lr=${learning_rate} \
    agent.config.load_dino=True \
    agent.config.freeze_dino=True \
    agent.config.dino_load_method=transformers \
    agent.config.dino_embed_dim=1024 \
    agent.config.dino_transformers_path=${DINO_MODEL_ROOT:-models/dino}/dinov3-vitl16-pretrain-lvd1689m/ \
    agent.config.ckpt_path=ckpts_e2e/transfuser_dino_vitl16 \
    agent.config.T_max=${max_epochs} \
    experiment_name=${EXPERIMENT_NAME} \
    train_test_split=${TRAIN_TEST_SPLIT} \
    cache_path=${CACHE_PATH} \
    use_cache_without_dataset=true \
    force_cache_computation=false \
    trainer.params.max_epochs=${max_epochs} \
    dataloader.params.batch_size=${batch_size} \
    seed=${seed}

python navsim/planning/script/run_training.py \
    agent=${AGENT} \
    agent.lr=${learning_rate} \
    agent.config.load_dino=True \
    agent.config.freeze_dino=True \
    agent.config.dino_load_method=transformers \
    agent.config.dino_embed_dim=384 \
    agent.config.dino_transformers_path=${DINO_MODEL_ROOT:-models/dino}/dinov3-vits16plus-pretrain-lvd1689m/ \
    agent.config.ckpt_path=ckpts_e2e/transfuser_dino_vits16plus \
    agent.config.T_max=${max_epochs} \
    experiment_name=${EXPERIMENT_NAME} \
    train_test_split=${TRAIN_TEST_SPLIT} \
    cache_path=${CACHE_PATH} \
    use_cache_without_dataset=true \
    force_cache_computation=false \
    trainer.params.max_epochs=${max_epochs} \
    dataloader.params.batch_size=${batch_size} \
    seed=${seed}

