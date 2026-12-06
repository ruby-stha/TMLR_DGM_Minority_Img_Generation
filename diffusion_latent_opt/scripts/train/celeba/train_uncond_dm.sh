#!/bin/bash -l
# Unconditional DDPM on CelebA

dataset=${1:?pass celeba, celeba_reduced_1 or celeba_reduced_2}
seed=${2:-42}

DATA_DIR=/shared/datasets/celeba/
OUTPUT_PATH=diffusion_latent_opt/run_logs/uncond_DM_results/CelebA/seed${seed}/${dataset}

DIFFUSION_FLAGS="--diffusion_steps 500 --noise_schedule cosine --learn_sigma True"
TRAIN_FLAGS="--batch_size 64 --lr 1e-4 --save_interval 45000 --weight_decay 0.05 --dropout 0.0 --lr_anneal_steps 90000"
MODEL_FLAGS="--image_size 64 --in_channels 3 --num_channels 64 --num_res_blocks 2 --attention_resolutions 16,8 --class_cond False --num_heads 2 --use_scale_shift_norm True"

python diffusion_latent_opt/mimic-cmnist-train-diffusion.py $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS \
    --seed "${seed}" \
    --output_path "${OUTPUT_PATH}" \
    --data_dir "${DATA_DIR}" \
    --dataset_name "${dataset}"
