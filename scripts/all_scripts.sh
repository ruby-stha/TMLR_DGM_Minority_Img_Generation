#!/bin/bash

############### GAN ###############
# Train
python train_dcgan.py --config ./configs/gan/gan_config.yaml
# Interventional Generation: Example MIMIC
python generate_conditional_dcgan.py --output_dir sample_folder --model_ckpt sample_ckpt.pth --n_labels 2 --n_classes 2 --hidden_dim 100 --dataset mimic
# Interventional generation: Example Co-occurrence MNIST
python generate_conditional_cooc.py logs/GAN/cooccurrence_mnist_cond_gan_config_xx --ckpt epoch100
############### VAE ###############
# Train
python train_vae.py --config ./configs/vae/cmnist_vae_config.yaml
# Interventional Generation: Example Colored MNIST
python generate_conditional_vae.py --config ./configs/vae/cmnist_vae_generate.yaml --bias_ratio 5pct --generate_for minority
# Interventional Generation: Example Co-occurrence MNIST
python generate_conditional_cooc.py logs/VAE/cooccurrence_mnist_cond_vae_config_xx --ckpt epoch400
# CF Generation: Example Colored MNIST
python generate_conditional_vae.py --config ./configs/vae/cmnist_vae_generate.yaml --bias_ratio 5pct \
    --generate_for minority --CF True --inferred_gen_category same_color
# CF Generation: Example Co-occurrence MNIST
python generate_conditional_cooc.py logs/VAE/cooccurrence_mnist_cond_vae_config_xx --ckpt epoch400 \
    --modes same_digit1_change_digit2 same_digit2_change_digit1 --parent-seed 10

############### Training and testing classifiers or oracle, Colored MNIST Example ###############
python train_cls.py --config ./configs/gan/cmnist_cls_config_latent_opt.yaml
python train_cls.py --config ./configs/oracle/cmnist.yaml
python test_cls.py --config ./configs/gan/cmnist_cls_config_latent_opt.yaml --to_test lbl1 --log_dir test_root_path