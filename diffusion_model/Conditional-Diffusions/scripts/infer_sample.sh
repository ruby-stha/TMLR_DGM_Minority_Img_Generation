#!/bin/bash

#CMNIST
export DIFFUSION_FLAGS="--diffusion_steps 500 --noise_schedule linear"
export MODEL_FLAGS='--image_size 28 --img_channels 3 --num_classes 10 --num_channels 64 --num_res_blocks 2 --attention_resolutions 7,4 --class_cond True --learn_sigma True --noise_schedule linear --num_heads 2 --use_scale_shift_norm True'

model_paths=(
     "/shared/datasets/CMnist/OneHot/one_hot_cmnist_CDM/train/5pct/ema_0.9999_050000.pt"
)

log_dirs=(
    "/shared/datasets/projects/DGM_Analysis_Minority_Generation/diffusion_model/Conditional-Diffusions/CMNIST/Test/infer/"
)

data_paths=(
    "/shared/datasets/CMnist/5pct/"
)

for i in "${!model_paths[@]}"; do
    export OPENAI_LOGDIR="${log_dirs[i]}"
    CUDA_VISIBLE_DEVICES=0 python3 infer_gen.py --model_path "${model_paths[i]}" $MODEL_FLAGS $DIFFUSION_FLAGS --batch_size 250 --data_dir "${data_paths[i]}" --seed 42 --color_cf True --sample_count 250
    CUDA_VISIBLE_DEVICES=0 python3 infer_gen.py --model_path "${model_paths[i]}" $MODEL_FLAGS $DIFFUSION_FLAGS --batch_size 250 --data_dir "${data_paths[i]}" --seed 42 --color_cf False --sample_count 250
done

#MIMIC
export DIFFUSION_FLAGS="--diffusion_steps 500 --noise_schedule linear"
export MODEL_FLAGS="--image_size 64 --img_channels 1 --num_classes 2 --num_channels 64 --num_res_blocks 2 --attention_resolutions 32,16,8 --class_cond True --learn_sigma True --noise_schedule linear --num_heads 2 --use_scale_shift_norm True"

data_paths=(
    "/shared/datasets/mimic_64_all_ratios/5pct/"
)

model_paths=(
    "/shared/datasets/projects/DGM_Analysis_Minority_Generation/diffusion_model/Conditional-Diffusions/MIMIC/Seed1/5pct/ema_0.9999_000000.pt"
)

log_dirs=(
    "./MIMIC/Seed1/infer_5/"
)

seeds=(
    42
)

for i in "${!model_paths[@]}"; do
    export OPENAI_LOGDIR="${log_dirs[i]}"
    CUDA_VISIBLE_DEVICES=1 python3 infer_gen.py --model_path "${model_paths[i]}" $MODEL_FLAGS $DIFFUSION_FLAGS --batch_size 640 --data_dir "${data_paths[i]}" --seed "${seeds[i]}" --color_cf False --sample_count 6400
    CUDA_VISIBLE_DEVICES=4 python3 infer_gen.py --model_path "${model_paths[i]}" $MODEL_FLAGS $DIFFUSION_FLAGS --batch_size 640 --data_dir "${data_paths[i]}" --seed "${seeds[i]}" --color_cf True --sample_count 6400
done