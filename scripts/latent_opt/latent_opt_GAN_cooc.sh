#!/bin/bash
# Run from the repository root. The GAN comes from train_dcgan.py with configs/gan/cooccurrence_mnist_gan_config.yaml,
# the classifiers from train_cls.py with configs/gan/cooccurrence_mnist_cls_config_latent_opt.yaml
# (training_mode lbl1 and lbl2), each with use_wandb: false so that its run directory holds only its config.

python -m GAN_VAE_latent_opt.latent_opt_cooc \
logs/GAN/cooccurrence_mnist_gan_config_<timestamp> \
--gan-ckpt epoch100 \
--lbl1-cls-dir logs/cls_latent_opt/<lbl1_run_dir> \
--lbl2-cls-dir logs/cls_latent_opt/<lbl2_run_dir> \
--cls-ckpt best \
--lr 0.05 \
--n-steps 3000
