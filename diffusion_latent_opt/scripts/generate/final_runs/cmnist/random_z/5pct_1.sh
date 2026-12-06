#!/bin/bash -l

SEED=1
MODEL_FLAGS="--image_size 28 --attention_resolutions 7,4 --class_cond False --diffusion_steps 500 --learn_sigma True --noise_schedule linear --num_channels 64 --num_heads 2 --num_res_blocks 2 --resblock_updown False --use_fp16 False --use_scale_shift_norm True"
SAMPLE_FLAGS="--batch_size 200 --timestep_respacing 200"
DATAPATH='/shared/datasets/cmnist/5pct/'
BIASRATIO='5pct'
MODELPATH="./diffusion_latent_opt/final/cmnist/seed${SEED}/diffusion_iters/ddpm-cmnist-${BIASRATIO}/ema_0.9999_050000.pt"
CLASSIFIERPATH='./diffusion_latent_opt/scripts/generate/final_runs/cmnist/configs/run1/5pct_two_attr_config.yaml'
EXPNAME='cmnist_dime'
CF_TYPE='random_z'

# parameters of the sampling
S=200
CLASS_SCALE=0.2
USE_CE_LOSS=True
USE_TRAIN=True #Lopt from train data
QUERYLABEL=-1
TARGETLABEL=-1
IMAGESIZE=28  # dataset shape

OUTPUT_PATH="./diffusion_latent_opt/final/cmnist/latent_opt_two_cls/${CF_TYPE}/Seed_${SEED}/${BIASRATIO}"

python -W ignore ./diffusion_latent_opt/./diffusion_latent_opt/main_with_two_cls_interventional.py $MODEL_FLAGS $SAMPLE_FLAGS \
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
  --cf_type $CF_TYPE