#!/bin/bash

python GAN_VAE_latent_opt/latent_opt.py \
--LR 0.05 \
--hidden_dim 32 \
--dataset_name cmnist \
--data_path /home/all_data/cmnist/5pct/train/ \
--log_dir /home/all_model_generations/latent_opt_VAE_shared_space_sample_based/run1 \
--output_dir 5pct_vae_uncond \
--bias_ratio 5pct \
--gen_chkpt_path root_path/cmnist_uncond_vae_config.yaml \
--lbl1_classifier_config_path root_path/lbl1_cls_latent_opt_config.yaml \
--lbl2_classifier_config_path root_path/lbl2_cls_latent_opt_config.yaml \
--model_type VAE \
--no_of_images_to_generate 25000 \
--no_of_optim_steps 1000 \
--batch_size 1 \
--exp_count 1 \
--sample_category same_color \
--CF \
--shared_latent