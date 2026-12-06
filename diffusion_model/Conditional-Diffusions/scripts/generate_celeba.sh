#!/bin/bash
# Random and counterfactual generation with a conditional DM on CelebA, 3,000 images per subgroup.

run_dir=${1:?pass a training run directory}
source "$run_dir/flags.sh"
seed=${2:-$SEED}

for out in samples_random infer; do
    if [[ -e $run_dir/$out ]]; then echo "$run_dir/$out already exists, refusing to overwrite" >&2; exit 1; fi
done

SAMPLE_FLAGS="--model_path $run_dir/ema_0.9999_090000.pt --dataset_name $DATASET --batch_size 500 --sample_count 3000 --seed $seed"

set -e
OPENAI_LOGDIR=$run_dir/samples_random python rand_sample.py $MODEL_FLAGS $DIFFUSION_FLAGS $SAMPLE_FLAGS
# color_cf True keeps the hair of the parent and changes the gender, False keeps the gender and changes the hair
OPENAI_LOGDIR=$run_dir/infer python infer_gen.py $MODEL_FLAGS $DIFFUSION_FLAGS $SAMPLE_FLAGS --data_dir "$DATA_DIR" --color_cf True
OPENAI_LOGDIR=$run_dir/infer python infer_gen.py $MODEL_FLAGS $DIFFUSION_FLAGS $SAMPLE_FLAGS --data_dir "$DATA_DIR" --color_cf False
python save_png.py "$run_dir/samples_random" "$run_dir/infer/same_hair_changed_gender" "$run_dir/infer/same_gender_changed_hair"
