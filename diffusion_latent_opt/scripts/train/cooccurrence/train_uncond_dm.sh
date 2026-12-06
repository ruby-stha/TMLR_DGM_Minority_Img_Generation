#!/bin/bash -l
# Unconditional DDPM on Co-occurrence MNIST. Run from diffusion_latent_opt/.

split=${1:?pass a split, e.g. 0.95} #Correlation strength
seed=${2:?pass a seed, e.g. 42}

DATA_DIR=/shared/datasets/cooccurrence_1x2/splits/train_${split}.csv
OUTPUT_PATH=run_logs/uncond_DM_results/Cooccurrence1x2/${split}_seed${seed}

DIFFUSION_FLAGS="--diffusion_steps 500 --noise_schedule linear --learn_sigma True --rescale_learned_sigmas True --rescale_timesteps True"
TRAIN_FLAGS="--batch_size 64 --lr 1e-4 --save_interval 45000 --weight_decay 0.05 --dropout 0.0 --lr_anneal_steps 90000"
MODEL_FLAGS="--image_size 32 --in_channels 1 --channel_mult 1,2,2,2 --num_channels 64 --num_res_blocks 2 --attention_resolutions 16,8 --class_cond False --num_heads 2 --use_scale_shift_norm True"

# main_dime_cooc.py rebuilds the model and finds the dataset from flags.sh
mkdir -p "${OUTPUT_PATH}"
cat > "${OUTPUT_PATH}/flags.sh" <<FLAGS
DIFFUSION_FLAGS="$DIFFUSION_FLAGS"
TRAIN_FLAGS="$TRAIN_FLAGS"
MODEL_FLAGS="$MODEL_FLAGS"
DATA_DIR="$DATA_DIR"
SEED=$seed
FLAGS

python mimic-cmnist-train-diffusion.py $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS \
    --seed "${seed}" \
    --output_path "${OUTPUT_PATH}" \
    --data_dir "${DATA_DIR}" \
    --dataset_name cooccurrence_1x2
