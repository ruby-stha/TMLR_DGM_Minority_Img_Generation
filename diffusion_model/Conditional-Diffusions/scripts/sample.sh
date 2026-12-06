#!/bin/bash

# CMNIST
export DIFFUSION_FLAGS="--diffusion_steps 500 --noise_schedule linear"
export MODEL_FLAGS='--image_size 28 --img_channels 3 --num_classes 10 --num_channels 64 --num_res_blocks 2 --attention_resolutions 7,4 --class_cond True --learn_sigma True --noise_schedule linear --num_heads 2 --use_scale_shift_norm True'

model_paths=(
    "./CMNIST/Seed1/5pct/ema_0.9999_050000.pt"
)

data_paths=(
)

log_dirs=(
    "./CMNIST/Seed1/samples_5/random/"
)


for i in "${!model_paths[@]}"; do
    export OPENAI_LOGDIR="${log_dirs[i]}"
    CUDA_VISIBLE_DEVICES=0 python3 rand_sample.py --model_path "${model_paths[i]}" $MODEL_FLAGS $DIFFUSION_FLAGS --batch_size 250 --seed 42 --sample_count 250
done

#MIMIC
export DIFFUSION_FLAGS="--diffusion_steps 500 --noise_schedule linear"
export MODEL_FLAGS='--image_size 64 --img_channels 1 --num_classes 2 --num_channels 64 --num_res_blocks 2 --attention_resolutions 32,16,8 --class_cond True --learn_sigma True --noise_schedule linear --num_heads 2 --use_scale_shift_norm True'

model_paths=(
    "./CMNIST/Seed1/5pct/ema_0.9999_000000.pt"
)

data_paths=(
)

log_dirs=(
    "./MIMIC/Seed1/samples_5/random/"
)


for i in "${!model_paths[@]}"; do
    export OPENAI_LOGDIR="${log_dirs[i]}"
    CUDA_VISIBLE_DEVICES=1 python3 rand_sample.py --model_path "${model_paths[i]}" $MODEL_FLAGS $DIFFUSION_FLAGS --batch_size 640 --seed 42 --sample_count 6400
done
