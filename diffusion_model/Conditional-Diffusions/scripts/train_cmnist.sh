#!/bin/bash

data_paths=(
    "/shared/datasets/cmnist/5pct"
)

log_dirs=(
    "./CMNIST/Seed1/5pct/"
)

export DIFFUSION_FLAGS="--diffusion_steps 500 --noise_schedule linear"
export TRAIN_FLAGS='--batch_size 32 --lr 1e-4 --save_interval 25000 --weight_decay 0.05 --dropout 0.0 --lr_anneal_steps 50000'
export MODEL_FLAGS='--image_size 28 --img_channels 3 --num_classes 10 --num_channels 64 --num_res_blocks 2 --attention_resolutions 7,4 --class_cond True --learn_sigma True --noise_schedule linear --num_heads 2 --use_scale_shift_norm True'

for i in "${!data_paths[@]}"; do
    export OPENAI_LOGDIR="${log_dirs[i]}"
    CUDA_VISIBLE_DEVICES=3 python3 image_train.py --data_dir "${data_paths[i]}" $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS --seed 42 --oversample False
done

log_dirs=(
     "./CMNIST/Seed1/Oversample/5pct"
)

for i in "${!data_paths[@]}"; do
    export OPENAI_LOGDIR="${log_dirs[i]}"
    CUDA_VISIBLE_DEVICES=3 python3 image_train.py --data_dir "${data_paths[i]}" $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS --seed 42 --oversample True
done