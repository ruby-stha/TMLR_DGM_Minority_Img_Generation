#!/bin/bash -l
# DiME counterfactuals on CelebA
# same_lbl1 keeps the parent's gender and changes the hair color, same_lbl2 keeps the hair color and changes the gender.

dataset=${1:?pass celeba, celeba_reduced_1 or celeba_reduced_2}
cls_variant=${2:-$dataset}
gen_seed=${3:-42}

DATA_DIR=/shared/datasets/celeba/
MODEL_PATH=diffusion_latent_opt/run_logs/uncond_DM_results/CelebA/seed42/${dataset}/ema_0.9999_090000.pt
CLS_ROOT=diffusion_latent_opt/run_logs/densenet_cls/CelebA/seed42
GENDER_CLS=${CLS_ROOT}/${cls_variant}_gender/$([[ ${cls_variant} == celeba_balanced ]] && echo best || echo last).pt
HAIR_CLS=${CLS_ROOT}/${cls_variant}_hair/last.pt

MODEL_FLAGS="--image_size 64 --in_channels 3 --num_channels 64 --num_res_blocks 2 --attention_resolutions 16,8 --class_cond False --num_heads 2 --use_scale_shift_norm True --diffusion_steps 500 --noise_schedule cosine --learn_sigma True"
SAMPLE_FLAGS="--batch_size 50 --timestep_respacing 200 --start_step 112 --classifier_scale 25 --use_logits False --use_CELoss False --use_sampling_on_x_t True"

declare -A TARGETS=([minority]="0,1 1,0" [majority]="0,0 1,1")
for category in same_lbl1 same_lbl2; do
    OUTPUT_PATH=diffusion_latent_opt/run_logs/latent_opt_two_cls/CelebA/inferred_z/seed${gen_seed}/${dataset}_cls-${cls_variant}_${category}
    for generate_for in minority majority; do
        for target in ${TARGETS[$generate_for]}; do
            python -W ignore diffusion_latent_opt/main_with_two_cls_cf.py $MODEL_FLAGS $SAMPLE_FLAGS \
                --output_path "${OUTPUT_PATH}" --exp_name "dime_${category}" \
                --dataset CelebA --dataset_name "${dataset}" --data_dir "${DATA_DIR}" --model_path "${MODEL_PATH}" \
                --classifier_path_lbl1 "${GENDER_CLS}" --classifier_path_lbl2 "${HAIR_CLS}" \
                --lbl1_count 2 --lbl2_count 2 --cf_type inferred_z --generate_for "${generate_for}" --category "${category}" \
                --per_subgroup_count 3000 --only_subgroup "${target}" \
                --save_x_t False --save_z_t False --save_images True --seed "${gen_seed}" || exit 1
        done
    done
done
