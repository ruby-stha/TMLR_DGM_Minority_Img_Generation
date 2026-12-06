import torch
import blobfile as bf
from collections import defaultdict
import random
import sys
sys.path.append(".")
from models.VAE.VAEModel.VAEMain import VAEMain
from core.classifier.densenet import ClassificationModel
from core.image_datasets_two_cls import CelebA

def get_data_and_model(config, device):
    vae_model_lbl1 = VAEMain(**config['vae_cls_params']).to(device)
    vae_model_lbl2 = VAEMain(**config['vae_cls_params']).to(device)
    lbl1_ckpt_path = config["test_checkpoints"]["lbl1_vae"]
    lbl2_ckpt_path = config["test_checkpoints"]["lbl2_vae"]
    
    lbl1_best_model = torch.load(lbl1_ckpt_path)
    vae_model_lbl1.load_state_dict(lbl1_best_model)

    lbl2_best_model = torch.load(lbl2_ckpt_path)
    vae_model_lbl2.load_state_dict(lbl2_best_model)

    return vae_model_lbl1, vae_model_lbl2


def load_celeba_classifier(path, device, task):
    classifier = ClassificationModel(pretrained=False, path_to_weights=path).to(device)
    if classifier.task != task:
        raise ValueError(f"{path} is a {classifier.task!r} classifier, expected {task!r}")
    return classifier.eval().requires_grad_(False)


def get_subgroups(lbl1_count, lbl2_count):

    minority_map, majority_map = {}, {}

    for i in range(lbl1_count):
        for j in range(lbl2_count):
            if i == j:
                majority_map[(i,j)] = []
            else:
                minority_map[(i,j)] = []

    return majority_map, minority_map


def get_subgroup_files(subgroups, data_dir):

    for entry in sorted(bf.listdir(data_dir)):

        full_path = bf.join(data_dir, entry)
        ext = entry.split(".")[-1]

        if "." in entry and ext.lower() in ["jpg", "jpeg", "png", "gif"]:
            
            color, digit = entry.split('.')[0].split('_')[-1], entry.split('.')[0].split('_')[-2]

            key = (int(digit), int(color))
            
            if key in subgroups.keys():
                subgroups[key].append(full_path)

        elif bf.isdir(full_path):
            get_subgroup_files(subgroups, full_path)

    return subgroups


def get_celeba_subgroup_files(subgroups, data_dir, dataset_name, image_size):
    # CelebA labels come from the csvs, not the filenames; keys are (Female, Hair_Color) = (lbl1, lbl2)
    dataset = CelebA(data_dir, dataset_name, image_size, "train")
    for file_name, (hair, female) in zip(dataset.x, dataset.all_attr):
        key = (int(female), int(hair))
        if key in subgroups:
            subgroups[key].append(bf.join(dataset.img_dir, file_name))
    return subgroups


def get_parent_samples_for_min_groups(maj_groups, min_groups, sample_count, same_lbl2=False):

    for (lbl1, lbl2) in min_groups:

        for i in range(sample_count):

            parent = random.choice(maj_groups[(lbl2, lbl2)]) if same_lbl2 else random.choice(maj_groups[(lbl1, lbl1)])
            
            min_groups[(lbl1, lbl2)].append(parent)


def get_parent_samples_for_maj_groups(maj_groups, min_groups, sample_count, same_lbl2=False):
    possible_parents = defaultdict(list)
    for (lbl1, lbl2), values in min_groups.items():
        possible_parents[lbl2 if same_lbl2 else lbl1].extend(values)

    for (lbl1, lbl2) in maj_groups:

        for i in range(sample_count):

            parent = random.choice(possible_parents[lbl2]) if same_lbl2 else random.choice(possible_parents[lbl1])
            
            maj_groups[(lbl1, lbl2)].append(parent)