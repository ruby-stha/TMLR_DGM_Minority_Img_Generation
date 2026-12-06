#!/bin/bash
# Conditional DM on Co-occurrence MNIST

split=${1:?pass a split, e.g. 0.95}
shift
seed=42
if [[ $1 =~ ^[0-9]+$ ]]; then seed=$1; shift; fi
weighting=noweight
if [[ " $* " == *" --oversample True "* ]]; then weighting=weight; fi

run_dir=../../logs/Diffusion/cooccurrence_1x2_${split}_onehot_${weighting}_seed${seed}_diffusion_$(date +%Y%m%d_%H%M%S)
mkdir -p "$run_dir"

DIFFUSION_FLAGS="--diffusion_steps 500 --noise_schedule linear"
TRAIN_FLAGS="--batch_size 64 --lr 1e-4 --save_interval 45000 --weight_decay 0.05 --dropout 0.0 --lr_anneal_steps 90000"
MODEL_FLAGS="--image_size 32 --img_channels 1 --num_classes 10 --num_channels 64 --num_res_blocks 2 --attention_resolutions 16,8 --class_cond True --learn_sigma True --noise_schedule linear --num_heads 2 --use_scale_shift_norm True"
DATA_FLAGS="--dataset_name cooccurrence_1x2 --data_dir /shared/datasets/cooccurrence_1x2/splits/train_${split}.csv --oversample False --seed $seed"

# generate_cooc.py reads the model, data and seed from here
cat > "$run_dir/flags.sh" <<FLAGS
DIFFUSION_FLAGS="$DIFFUSION_FLAGS"
TRAIN_FLAGS="$TRAIN_FLAGS"
MODEL_FLAGS="$MODEL_FLAGS"
DATA_FLAGS="$DATA_FLAGS"
EXTRA_FLAGS="$*"
FLAGS
echo "Run directory: $run_dir"

export OPENAI_LOGDIR=$run_dir
python image_train.py $DATA_FLAGS $MODEL_FLAGS $DIFFUSION_FLAGS $TRAIN_FLAGS "$@" || exit 1
