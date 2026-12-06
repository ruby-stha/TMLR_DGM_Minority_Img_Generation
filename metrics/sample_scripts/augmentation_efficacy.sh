#Train classifier on the augmented dataset
python train_cls.py --config ./metrics/configs/[cmnist, mimic]_aug_eff.yaml

#Test on the original test set
python test_cls.py --config ./metrics/configs/[cmnist, mimic]_aug_eff.yaml

# Co-occurrence MNIST: build the augmented training CSV, set it as train_data_path in cooc_aug_eff.yaml,
# then train and test once with training_mode lbl1 and once with lbl2
python ./metrics/post_generation_check/build_aug_csv_cooc.py /shared/datasets/cooccurrence_1x2/splits/train_0.95.csv \
sample_path/generated_0.95 logs/aug_csv/train_0.95_generated_seed10.csv
python train_cls.py --config ./metrics/configs/cooc_aug_eff.yaml
python test_cls.py --config ./metrics/configs/cooc_aug_eff.yaml --to_test lbl1

# CelebA: list the generations of one run (all four subgroups), then train the gender classifier on the real
# training split plus that list;
python ./metrics/post_generation_check/build_aug_csv_celeba.py logs/aug_csv/celeba_generated.csv \
sample_path/celeba/samples_random/images
python diffusion_latent_opt/train_densenet_celeba.py --dataset_name celeba --task gender \
--aug_csv logs/aug_csv/celeba_generated.csv --data_dir /shared/datasets/celeba/ \
--output_path diffusion_latent_opt/run_logs/densenet_cls/CelebA/seed42/celeba_gender_aug_generated --seed 42
