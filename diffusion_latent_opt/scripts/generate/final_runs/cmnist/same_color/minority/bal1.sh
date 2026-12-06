#!/bin/bash -l

SEED=1
MODEL_FLAGS="--image_size 28 --attention_resolutions 7,4 --class_cond False --diffusion_steps 500 --learn_sigma True --noise_schedule linear --num_channels 64 --num_heads 2 --num_res_blocks 2 --resblock_updown False --use_fp16 False --use_scale_shift_norm True"
SAMPLE_FLAGS="--batch_size 250 --timestep_respacing 200"
DATAPATH='/home/all_data/cmnist/ColoredMNIST-BalancedCls-V3'
BIASRATIO='bal'
MODELPATH="./diffusion_latent_opt/final/cmnist/seed${SEED}/diffusion_iters/ddpm-cmnist-${BIASRATIO}/ema_0.9999_050000.pt"
CLASSIFIERPATH='./diffusion_latent_opt/scripts/generate/final_runs/cmnist/configs/run1/bal_two_attr_config.yaml'
EXPNAME='cmnist_dime'
CATEGORY='same_lbl2'
GENERATE_FOR='minority'
CF_TYPE='inferred_z'

# parameters of the sampling
S=100
CLASS_SCALE=3.5
USE_CE_LOSS=True
USE_TRAIN=True #Lopt from train data
QUERYLABEL=-1
TARGETLABEL=-1
IMAGESIZE=28  # dataset shape
LBL1_COUNT=10
LBL2_COUNT=10
PER_SUBGROUP_COUNT=250
N_SUBGROUPS=90 #for minority

OUTPUT_PATH="./diffusion_latent_opt/final/cmnist/latent_opt_two_cls/${CF_TYPE}/Seed_${SEED}/${BIASRATIO}/${CATEGORY}"

python -W ignore ./diffusion_latent_opt/main_with_two_cls_cf.py $MODEL_FLAGS $SAMPLE_FLAGS \
  --query_label $QUERYLABEL --target_label $TARGETLABEL \
  --output_path $OUTPUT_PATH \
  --start_step $S --dataset 'CMNIST' --data_dir $DATAPATH \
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