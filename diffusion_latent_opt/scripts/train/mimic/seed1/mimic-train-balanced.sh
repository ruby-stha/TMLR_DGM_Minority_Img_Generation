#!/bin/bash -l

SEED=1
DIFF_STEPS=500
NITERS=90000
NHEADS=2
TRAIN_FLAGS="--batch_size 32 --lr 1e-4 --save_interval 10000 --weight_decay 0.05 --dropout 0.0 --lr_anneal_steps ${NITERS}"
MODEL_FLAGS="--image_size 64 --in_channels 1 --attention_resolutions 32,16,8 --class_cond False --diffusion_steps ${DIFF_STEPS} --learn_sigma True --noise_schedule linear --num_channels 64 --num_heads ${NHEADS} --num_res_blocks 2 --resblock_updown False --use_fp16 False --use_scale_shift_norm True"
OUTPUT_PATH="./diffusion_latent_opt/final/mimic/seed_${SEED}/diff_steps_${DIFF_STEPS}_nheads_${NHEADS}_iters_${NITERS}/ddpm-mimic-bal"
echo "Training diffusor"

python mimic-cmnist-train-diffusion.py $TRAIN_FLAGS $MODEL_FLAGS \
                                            --seed $SEED \
                                            --output_path $OUTPUT_PATH \
                                            --data_dir '/home/all_data/mimic_64_all_ratios/balanced' \
                                            --dataset_name 'mimic'
