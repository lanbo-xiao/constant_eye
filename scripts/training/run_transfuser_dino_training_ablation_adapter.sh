#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../env.sh"

set -e  # Exit on any error


# Configuration
AGENT="transfuser_dino_agent"
TRAIN_TEST_SPLIT=navtrain
# CACHE_PATH=${NAVSIM_CACHE_ROOT}/navtrain_cache_dino_pt
CACHE_PATH=${NAVSIM_CACHE_ROOT}/navtrain_cache_only_image_pt

EXPERIMENT_NAME=training_transfuser_dino_agent_ablation_adapter
load_dino=True
freeze_dino=True
little_training=False
use_qformer=False
use_cnn=True
max_epochs=100
batch_size=32
learning_rate=3e-4
seed=83

python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_training.py \
    agent=${AGENT} \
    agent.lr=${learning_rate} \
    agent.config.load_dino=${load_dino} \
    agent.config.freeze_dino=${freeze_dino} \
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
    dataloader.params.num_workers=3 \
    dataloader.params.prefetch_factor=2 \
    trainer.params.check_val_every_n_epoch=3 \
    trainer.params.precision=bf16-mixed \


# cd "${NAVSIM_DEVKIT_ROOT}"
# bash scripts/evaluation/run_transfuser_dinoe2e_benchmark.sh

# use_cnn=False
# python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_training.py \
#     agent=${AGENT} \
#     agent.lr=${learning_rate} \
#     agent.config.load_dino=${load_dino} \
#     agent.config.freeze_dino=${freeze_dino} \
#     agent.config.use_qformer=${use_qformer} \
#     agent.config.use_cnn=${use_cnn} \
#     agent.config.T_max=${max_epochs} \
#     little_training=${little_training} \
#     experiment_name=${EXPERIMENT_NAME} \
#     train_test_split=${TRAIN_TEST_SPLIT} \
#     cache_path=${CACHE_PATH} \
#     use_cache_without_dataset=true \
#     force_cache_computation=false \
#     trainer.params.max_epochs=${max_epochs} \
#     dataloader.params.batch_size=${batch_size} \
#     seed=${seed} \
#     dataloader.params.num_workers=3 \
#     dataloader.params.prefetch_factor=2 \
#     trainer.params.check_val_every_n_epoch=3 \
#     trainer.params.precision=bf16-mixed \
