#!/bin/bash -l

SEED=1
DIFF_STEPS=500
NHEADS=2
BATCH_SIZE=250
NSTEPS=90000
MODEL_FLAGS="--image_size 64 --in_channels 1 --attention_resolutions 32,16,8 --class_cond False --diffusion_steps ${DIFF_STEPS} --learn_sigma True --noise_schedule linear --num_channels 64 --num_heads ${NHEADS} --num_res_blocks 2 --resblock_updown False --use_fp16 False --use_scale_shift_norm True"
SAMPLE_FLAGS="--batch_size ${BATCH_SIZE} --timestep_respacing 200"
DATAPATH='/home/all_data/mimic_64_all_ratios/0.5pct'
BIASRATIO='pt5'
MODELPATH="./diffusion_latent_opt/final/mimic/seed_${SEED}/diff_steps_${DIFF_STEPS}_nheads_${NHEADS}_iters_${NSTEPS}/ddpm-mimic-${BIASRATIO}/ema_0.9999_090000.pt"
CLASSIFIERPATH='./diffusion_latent_opt/scripts/generate/final_runs/mimic/configs/bal_two_attr_config.yaml'
EXPNAME='mimic_dime'
CATEGORY='same_lbl2'
GENERATE_FOR='minority'
CF_TYPE='inferred_z'

# parameters of the sampling
S=110
CLASS_SCALE=4
USE_CE_LOSS=True
USE_TRAIN=True #Lopt from train data
QUERYLABEL=-1
TARGETLABEL=-1
IMAGESIZE=64  # dataset shape
LBL1_COUNT=2
LBL2_COUNT=2
PER_SUBGROUP_COUNT=2500 #6250
N_SUBGROUPS=2 #for minority

OUTPUT_PATH="./diffusion_latent_opt/final/mimic/latent_opt_two_cls_correction_analysis/balanced_cls/${CF_TYPE}/Seed_${SEED}/${BIASRATIO}/${CATEGORY}"

python -W ignore ./diffusion_latent_opt/main_with_two_cls_cf.py $MODEL_FLAGS $SAMPLE_FLAGS \
  --query_label $QUERYLABEL --target_label $TARGETLABEL \
  --output_path $OUTPUT_PATH \
  --start_step $S --dataset 'MIMIC' --data_dir $DATAPATH \
  --exp_name $EXPNAME \
  --model_path $MODELPATH --classifier_scale $CLASS_SCALE \
  --classifier_path $CLASSIFIERPATH --seed $SEED \
  --use_CELoss $USE_CE_LOSS \
  --save_x_t False --save_z_t False \
  --use_sampling_on_x_t True \
  --save_images True --image_size $IMAGESIZE \
  --use_train $USE_TRAIN \
  --cf_type $CF_TYPE \
  --category $CATEGORY \
  --generate_for $GENERATE_FOR \
  --lbl1_count $LBL1_COUNT --lbl2_count $LBL2_COUNT \
  --per_subgroup_count $PER_SUBGROUP_COUNT --n_subgroups $N_SUBGROUPS