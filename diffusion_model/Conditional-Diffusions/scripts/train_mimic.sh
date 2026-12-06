#!/bin/bash

export DIFFUSION_FLAGS="--diffusion_steps 500 --noise_schedule linear"
export TRAIN_FLAGS='--batch_size 32 --lr 1e-4 --save_interval 45000 --weight_decay 0.05 --dropout 0.0 --lr_anneal_steps 90000'
export MODEL_FLAGS='--image_size 64 --img_channels 1 --num_classes 2 --num_channels 64 --num_res_blocks 2 --attention_resolutions 32,16,8 --class_cond True --learn_sigma True --noise_schedule linear --num_heads 2 --use_scale_shift_norm True'

data_paths=(
    "/shared/datasets/mimic_64_all_ratios/5pct/train/"
)

log_dirs=(
    "./MIMIC/Seed1/5pct"
)

for i in "${!data_paths[@]}"; do
    export OPENAI_LOGDIR="${log_dirs[i]}"
    CUDA_VISIBLE_DEVICES=4 python3 image_train.py --data_dir "${data_paths[i]}" $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS --seed 42 --oversample False 
done


log_dirs=(
    "./MIMIC/Seed1/Oversample/5pct"
)

for i in "${!log_dirs[@]}"; do
    export OPENAI_LOGDIR="${log_dirs[i]}"
    CUDA_VISIBLE_DEVICES=4 python3 image_train.py --data_dir "${data_paths[i]}" $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS --seed 42 --oversample True 
done