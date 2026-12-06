#!/bin/bash -l
# DenseNet-121 guidance classifiers for CelebA, one for gender and one for hair color.
# celeba_balanced trains on the celeba training split with the four gender x hair subgroups drawn equally often

variant=${1:?pass celeba, celeba_reduced_1, celeba_reduced_2 or celeba_balanced}
seed=${2:-42}

DATA_DIR=/shared/datasets/celeba/
OUT_ROOT=diffusion_latent_opt/run_logs/densenet_cls/CelebA/seed${seed}
TRAIN_FLAGS="--epochs 5 --batch_size 64 --lr 1e-4 --weight_decay 0.5 --image_size 64 --input_size 224 --activation softplus --softplus_beta 10 --noise_std 1.0"

if [[ ${variant} == celeba_balanced ]]; then
    DATASET_FLAGS="--dataset_name celeba --balanced_sampling"
else
    DATASET_FLAGS="--dataset_name ${variant}"
fi

for task in gender hair; do
    SELECT=loss
    if [[ ${variant} == celeba_balanced && ${task} == gender ]]; then SELECT="acc_Female_male|blond"; fi
    python diffusion_latent_opt/train_densenet_celeba.py ${DATASET_FLAGS} --task ${task} --select_metric "${SELECT}" \
        ${TRAIN_FLAGS} --data_dir "${DATA_DIR}" --output_path "${OUT_ROOT}/${variant}_${task}" --seed "${seed}" || exit 1
done
