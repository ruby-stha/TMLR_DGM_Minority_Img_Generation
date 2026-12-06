#!/bin/bash -l

conda activate /home/miniconda3/envs/DL38
export CUDA_HOME='/home/miniconda3/envs/DL38'
export LIBRARY_PATH='/home/miniconda3/envs/DL38/lib'
export LD_LIBRARY_PATH='/home/miniconda3/envs/DL38/lib'
export CUDA_VISIBLE_DEVICES=0

# Training CMNIST
python ./BiaSwap/train.py --name cmnist_default_5pct --dataroot /shared/datasets/cmnist/5pct/train/align

# Generating CMNIST
python ./BiaSwap/test.py --bias_ratio=5pct --run_id=3 --checkpoints_dir=./BiaSwap/checkpoints --name=cmnist_default_5pct