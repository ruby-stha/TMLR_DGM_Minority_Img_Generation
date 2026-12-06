#!/bin/bash

python GAN_VAE_latent_opt/latent_opt.py \
--LR 0.05 \
--hidden_dim 100 \
--dataset_name cmnist \
--data_path /home/all_data/cmnist/1pct/train/ \
--log_dir /home/all_model_generations/latent_opt_GAN_standard/simple-mlp-cls \
--output_dir 1pct_gan_uncond \
--bias_ratio 1pct \
--gen_chkpt_path ckpt_root/uncondn_gan_ckpt_name.pth \
--lbl1_classifier_config_path sample_path_root/lbl1_sample_path.yaml \
--lbl2_classifier_config_path sample_path_root/lbl2_sample_path.yaml \
--model_type GAN \
--no_of_images_to_generate 25000 \
--no_of_optim_steps 1000 \
--batch_size 1 \
--exp_count 2