#!/bin/bash -l

conda activate /home/miniconda3/envs/DL38
export CUDA_HOME='/home/miniconda3/envs/DL38'
export LIBRARY_PATH='/home/miniconda3/envs/DL38/lib'
export LD_LIBRARY_PATH='/home/miniconda3/envs/DL38/lib'
export CUDA_VISIBLE_DEVICES=0

# Training MIMIC
python ./BiaSwap/train.py \
--name mimic_5pct_v_age_exp1 \
--img_channels 1 \
--lambda_L1 5.0 \
--lambda_GAN 0.5 \
--lambda_GAN_multiplier 1.0 \
--patch_num_crops 8 \
--spatial_code_ch 8 \
--patch_min_scale 0.125 \
--patch_max_scale 0.25 \
--cls_config ./BiaSwap/mimic_cls_config/sample_age_cls_config_5pct.yaml \
--dataroot /shared/datasets/mimic_biaswap_256/v_age/0.05/files/preproc_256x256/train/align \
--total_nimgs 600000 \
--save_freq 50000

# Generation
python ./BiaSwap/test.py --dataset mimic --name mimic_5pct_v_age_exp1 --bias_ratio 0.05 --checkpoints_dir ./BiaSwap/checkpoints --run_id 5pct_r1_500k