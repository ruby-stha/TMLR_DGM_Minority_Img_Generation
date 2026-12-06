#!/bin/bash

python ./metrics/post_generation_check/classification_result_check.py -dp \
sample_path/Generations/samples_Balanced/images \
sample_path/Generations/samples_95pct/images \
sample_path/Generations/samples_98pct/images \
sample_path/Generations/samples_99pct/images \
sample_path/Generations/samples_99_5pct/images


# Co-occurrence MNIST
python ./metrics/post_generation_check/correctness_check_cooc.py --data_root /shared/datasets/cooccurrence_1x2 -dp \
sample_path/generated_balanced \
sample_path/generated_0.95 \
sample_path/generated_0.98 \
sample_path/generated_0.99 \
sample_path/generated_0.995


# CelebA
python ./metrics/post_generation_check/correctness_check_celeba.py \
--gender_oracle path_to/celeba_gender_oracle.pt --hair_oracle path_to/celeba_hair_oracle.pt -dp \
sample_path/celeba/samples_random/images \
sample_path/celeba_reduced_1/samples_random/images \
sample_path/celeba_reduced_2/samples_random/images
