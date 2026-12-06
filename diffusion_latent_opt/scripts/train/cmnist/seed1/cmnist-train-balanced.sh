#!/bin/bash -l

SEED=1
TRAIN_FLAGS="--batch_size 32 --lr 1e-4 --save_interval 10000 --weight_decay 0.05 --dropout 0.0 --lr_anneal_steps 50000"
MODEL_FLAGS="--image_size 28 --attention_resolutions 7,4 --class_cond False --diffusion_steps 500 --learn_sigma True --noise_schedule linear --num_channels 64 --num_heads 2 --num_res_blocks 2 --resblock_updown False --use_fp16 False --use_scale_shift_norm True"
OUTPUT_PATH="./diffusion_latent_opt/final/cmnist/seed${SEED}/diffusion_v2_resblock_updown_False_fp16_False_nhead2_iters50k/ddpm-cmnist-bal"
echo "Training diffusor"

python mimic-cmnist-train-diffusion.py $TRAIN_FLAGS $MODEL_FLAGS \
                                            --seed $SEED \
                                            --output_path $OUTPUT_PATH \
                                            --dataset_name 'cmnist' \
                                            --data_dir '/home/all_data/cmnist/ColoredMNIST-BalancedCls-V3'
