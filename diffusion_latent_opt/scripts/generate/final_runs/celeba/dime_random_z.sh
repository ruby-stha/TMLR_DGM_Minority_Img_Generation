#!/bin/bash -l
# DiME interventional (random_z) generation on CelebA
# Guidance is skipped while sqrt(alpha_bar_t) < 0.22 (the first 30 steps): there the classifier gradient, divided by
# sqrt(alpha_bar_t), is large enough to wreck the image. As in the paper runs, the images come from 6 chunks of 500 per
# target with seeds <generation seed> * 10 + chunk, written into one folder.

dataset=${1:?pass celeba, celeba_reduced_1 or celeba_reduced_2}
gen_seed=${2:-42}

DATA_DIR=/shared/datasets/celeba/
MODEL_PATH=diffusion_latent_opt/run_logs/uncond_DM_results/CelebA/seed42/${dataset}/ema_0.9999_090000.pt
CLS_ROOT=diffusion_latent_opt/run_logs/densenet_cls/CelebA/seed42
OUTPUT_PATH=diffusion_latent_opt/run_logs/latent_opt_two_cls/CelebA/random_z/seed${gen_seed}/${dataset}_cls-${dataset}

MODEL_FLAGS="--image_size 64 --in_channels 3 --num_channels 64 --num_res_blocks 2 --attention_resolutions 16,8 --class_cond False --num_heads 2 --use_scale_shift_norm True --diffusion_steps 500 --noise_schedule cosine --learn_sigma True"
SAMPLE_FLAGS="--batch_size 80 --timestep_respacing 200 --start_step 200 --classifier_scale 3 --min_guidance_sqrt_alpha 0.22 --use_logits False --use_CELoss False --use_sampling_on_x_t True"

NUM_CHUNKS=6
for chunk in $(seq 0 $((NUM_CHUNKS - 1))); do
    python -W ignore diffusion_latent_opt/main_with_two_cls_interventional.py $MODEL_FLAGS $SAMPLE_FLAGS \
        --output_path "${OUTPUT_PATH}" --exp_name dime \
        --dataset CelebA --data_dir "${DATA_DIR}" --model_path "${MODEL_PATH}" \
        --classifier_path_lbl1 "${CLS_ROOT}/${dataset}_gender/last.pt" --classifier_path_lbl2 "${CLS_ROOT}/${dataset}_hair/last.pt" \
        --lbl1_count 2 --lbl2_count 2 --n_channels 3 --cf_type random_z \
        --per_subgroup_count $((3000 / NUM_CHUNKS)) --num_chunks ${NUM_CHUNKS} --chunk "${chunk}" \
        --save_x_t False --save_z_t False --save_images True --seed $((gen_seed * 10 + chunk)) || exit 1
done
