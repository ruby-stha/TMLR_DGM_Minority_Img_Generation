#!/bin/bash
# Run from the repository root. The VAE and its latent classifier heads come from train_vae.py with
# configs/vae/cooccurrence_mnist_vae_config.yaml. Runs random z and both counterfactual modes.

python -m GAN_VAE_latent_opt.latent_opt_vae_cooc \
logs/VAE/cooccurrence_mnist_vae_config_<timestamp> \
--vae-ckpt epoch400 \
--cls-ckpt last \
--modes random same_digit1_change_digit2 same_digit2_change_digit1 \
--lr 0.05 \
--n-steps 3000
