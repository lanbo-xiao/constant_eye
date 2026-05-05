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
seed=52
latent=True
learning_rate=3e-4
# agent.lr=${learning_rate} \

# CHECKPOINT_PATH=${CHECKPOINT_ROOT}/diffusiondrive/diffusiondrive_navsim_88p1_PDMS.pth
# agent_checkpoint_path=/ckpts/diffusiondrive_latent/epoch_status.ckpt
# CHECKPOINT_PATH=${NAVSIM_EXP_ROOT}/ckpts/diffusiondrive_latent/latent_diffusiondrive.ckpt


# dataloader.params.prefetch_factor=3 \
#CUDA_VISIBLE_DEVICES=0,1,2,3 

# python navsim/planning/script/run_training_benchmark_test.py \
#     agent=${AGENT} \
#     agent.lr=${learning_rate} \
#     agent.config.latent=${latent} \
#     little_training=${little_training} \
#     experiment_name=${EXPERIMENT_NAME} \
#     train_test_split=${TRAIN_TEST_SPLIT} \
#     cache_path=${CACHE_PATH} \
#     train_val_test_splits=default_benchmark_train_val_test_log_split \
#     use_cache_without_dataset=true \
#     force_cache_computation=false \
#     trainer.params.max_epochs=${max_epochs} \
#     dataloader.params.batch_size=${batch_size} \
#     seed=${seed} \
#     dataloader.params.num_workers=3 \
#     dataloader.params.prefetch_factor=2 \
#     trainer.params.check_val_every_n_epoch=3 \
#     trainer.params.precision=bf16-mixed \

# python navsim/planning/script/run_training_appearance_benchmark.py \
#     agent=${AGENT} \
#     agent.lr=${learning_rate} \
#     agent.config.latent=${latent} \
#     little_training=${little_training} \
#     experiment_name=${EXPERIMENT_NAME} \
#     train_test_split=${TRAIN_TEST_SPLIT} \
#     cache_path=${CACHE_PATH} \
#     train_val_test_splits=appearance_benchmark_train_val_test_log_split \
#     use_cache_without_dataset=true \
#     force_cache_computation=false \
#     trainer.params.max_epochs=${max_epochs} \
#     dataloader.params.batch_size=${batch_size} \
#     seed=${seed} \
#     dataloader.params.num_workers=3 \
#     dataloader.params.prefetch_factor=2 \
#     trainer.params.check_val_every_n_epoch=3 \
#     trainer.params.precision=bf16-mixed \


# AGENT="diffusiondrive_agent"

# EXPERIMENT_NAME=training_latent_diffusiondrive_agent
# max_epochs=100
# batch_size=64
# seed=46
# learning_rate=6e-4
# latent=True

# python navsim/planning/script/run_training_appearance_benchmark.py \
#     agent=${AGENT} \
#     agent.lr=${learning_rate} \
#     agent.config.latent=${latent} \
#     experiment_name=${EXPERIMENT_NAME} \
#     train_test_split=${TRAIN_TEST_SPLIT} \
#     cache_path=${CACHE_PATH} \
#     train_val_test_splits=default_benchmark_train_val_test_log_split \
#     use_cache_without_dataset=true \
#     force_cache_computation=false \
#     trainer.params.max_epochs=${max_epochs} \
#     dataloader.params.batch_size=${batch_size} \
#     seed=${seed} \
#     dataloader.params.num_workers=3 \
#     dataloader.params.prefetch_factor=2 \
#     trainer.params.check_val_every_n_epoch=3 \
#     trainer.params.precision=bf16-mixed \

# python navsim/planning/script/run_training_benchmark_test.py \
#     agent=${AGENT} \
#     agent.lr=${learning_rate} \
#     agent.config.latent=${latent} \
#     experiment_name=${EXPERIMENT_NAME} \
#     train_test_split=${TRAIN_TEST_SPLIT} \
#     cache_path=${CACHE_PATH} \
#     train_val_test_splits=appearance_benchmark_train_val_test_log_split \
#     use_cache_without_dataset=true \
#     force_cache_computation=false \
#     trainer.params.max_epochs=${max_epochs} \
#     dataloader.params.batch_size=${batch_size} \
#     seed=${seed} \
#     dataloader.params.num_workers=3 \
#     dataloader.params.prefetch_factor=2 \
#     trainer.params.check_val_every_n_epoch=3 \
#     trainer.params.precision=bf16-mixed \


AGENT="gtrs_dense_vov"
TRAIN_TEST_SPLIT=navtrain
CACHE_PATH=${NAVSIM_CACHE_ROOT}/navtrain_cache_only_image_pt
train_config="competition_training" # this config uses the entire navtrain dataset for training

EXPERIMENT_NAME=training_gtrs_dense_vov
CKPT_PATH=ckpts_benchmark/gtrs_benchmark_appearance
max_epochs=50
batch_size=32
seed=92
learning_rate=1e-4

python navsim/planning/script/run_training_appearance_benchmark.py \
    --config-name ${train_config} \
    agent=${AGENT} \
    agent.pdm_gt_path=${NAVSIM_TRAJPDM_ROOT}/ori/navtrain_benchmark_cotrain_16384.pkl \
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
    train_val_test_splits=competition_appearance_benchmark_train_val_test_log_split \
    use_cache_without_dataset=true \
    force_cache_computation=false \
    trainer.params.max_epochs=${max_epochs} \
    dataloader.params.batch_size=${batch_size} \
    seed=${seed} \
    dataloader.params.num_workers=3 \
    dataloader.params.prefetch_factor=2 \
    trainer.params.check_val_every_n_epoch=3 \
    trainer.params.precision=bf16-mixed \


# AGENT="diffusiondrive_agent"

# EXPERIMENT_NAME=training_latent_diffusiondrive_agent
# max_epochs=100
# batch_size=64
# seed=47
# learning_rate=6e-4
# latent=True

# python navsim/planning/script/run_training_appearance_benchmark.py \
#     agent=${AGENT} \
#     agent.lr=${learning_rate} \
#     agent.config.latent=${latent} \
#     experiment_name=${EXPERIMENT_NAME} \
#     train_test_split=${TRAIN_TEST_SPLIT} \
#     cache_path=${CACHE_PATH} \
#     train_val_test_splits=default_benchmark_train_val_test_log_split \
#     use_cache_without_dataset=true \
#     force_cache_computation=false \
#     trainer.params.max_epochs=${max_epochs} \
#     dataloader.params.batch_size=${batch_size} \
#     seed=${seed} \
#     dataloader.params.num_workers=3 \
#     dataloader.params.prefetch_factor=2 \
#     trainer.params.check_val_every_n_epoch=3 \
#     trainer.params.precision=bf16-mixed \
