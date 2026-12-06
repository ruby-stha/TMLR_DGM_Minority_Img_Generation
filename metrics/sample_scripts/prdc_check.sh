#!/bin/bash

python -W ignore ./metrics/post_generation_check/prdc_check.py -dp \
sample_path/Generations/samples_Balanced/images \
sample_path/Generations/samples_95pct/images \
sample_path/Generations/samples_98pct/images \
sample_path/Generations/samples_99pct/images \
sample_path/Generations/samples_99_5pct/images


# Co-occurrence MNIST example
python -W ignore ./metrics/post_generation_check/prdc_check_cooc.py --data_root /shared/datasets/cooccurrence_1x2 -dp \
sample_path/generated_balanced \
sample_path/generated_0.95 \
sample_path/generated_0.98 \
sample_path/generated_0.99 \
sample_path/generated_0.995


# CelebA example
python -W ignore ./metrics/post_generation_check/prdc_check_celeba.py --data_dir /shared/datasets/celeba -dp \
sample_path/celeba/samples_random/images \
sample_path/celeba_reduced_1/samples_random/images \
sample_path/celeba_reduced_2/samples_random/images
