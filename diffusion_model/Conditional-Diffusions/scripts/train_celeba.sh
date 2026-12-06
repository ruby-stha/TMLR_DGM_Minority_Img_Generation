#!/bin/bash
# Conditional DM on CelebA

dataset=${1:?pass celeba, celeba_reduced_1 or celeba_reduced_2}
shift
seed=42
if [[ $1 =~ ^[0-9]+$ ]]; then seed=$1; shift; fi
weighting=noweight
if [[ " $* " == *" --oversample True "* ]]; then weighting=weight; fi

run_dir=../../logs/Diffusion/${dataset}_onehot_${weighting}_seed${seed}_diffusion_$(date +%Y%m%d_%H%M%S)
mkdir -p "$run_dir"

DATA_DIR=/shared/datasets/celeba/
DIFFUSION_FLAGS="--diffusion_steps 500 --noise_schedule cosine"
TRAIN_FLAGS="--batch_size 64 --lr 1e-4 --save_interval 45000 --weight_decay 0.05 --dropout 0.0 --lr_anneal_steps 90000"
MODEL_FLAGS="--image_size 64 --img_channels 3 --num_classes 2 --num_channels 64 --num_res_blocks 2 --attention_resolutions 16,8 --class_cond True --learn_sigma True --num_heads 2 --use_scale_shift_norm True"
DATA_FLAGS="--dataset_name $dataset --data_dir $DATA_DIR --oversample False --seed $seed"

# generate_celeba.sh reads the model, data and seed from here
cat > "$run_dir/flags.sh" <<FLAGS
DATASET="$dataset"
DATA_DIR="$DATA_DIR"
SEED="$seed"
DIFFUSION_FLAGS="$DIFFUSION_FLAGS"
TRAIN_FLAGS="$TRAIN_FLAGS"
MODEL_FLAGS="$MODEL_FLAGS"
DATA_FLAGS="$DATA_FLAGS"
EXTRA_FLAGS="$*"
FLAGS
echo "Run directory: $run_dir"

export OPENAI_LOGDIR=$run_dir
python image_train.py $DATA_FLAGS $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS "$@" || exit 1
