import torch
from data.dataset import MainDataset
from models.VAE.VAEModel.VAEMain import VAEMain
from lightning_fabric.utilities.seed import seed_everything
import yaml
import numpy as np
import random
import blobfile as bf
from collections import defaultdict
import os
from PIL import Image
from torchvision.transforms import functional as trans_fn

def get_data_and_model(config, device):
     # For reproducibility
     seed = config['experiment_params']['manual_seed']
     seed_everything(seed)

     model_identifier = ""
     # Initializing/Setting up VAE Model, VAE Training Process, VAE Dataset
     vae_model = VAEMain(**config['vae_cls_params']).to(device)
     data = MainDataset(**config["data_params"])
     data.setup()

     ckpt_path = config["test_checkpoints"]["vae"]

     if ckpt_path!="":
          model_identifier = (ckpt_path.split("/")[-1]).split(".")[0]
          best_model = torch.load(ckpt_path)
          vae_model.load_state_dict(best_model)

     return data, vae_model, model_identifier


def get_config_from_file(args):     
     with open(args.filename, 'r') as file:
          try:
               config = yaml.safe_load(file)
          except yaml.YAMLError as exc:
               print(exc)
     return config

def resize_and_replace(root_path, img_size=28, rgb=True):
    for filename in os.listdir(root_path):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            # Load image
            input_path = os.path.join(root_path, filename)
            output_path = os.path.join(root_path, filename)
            img = Image.open(input_path)
            if rgb:
                img = img.convert("RGB")
            img = trans_fn.center_crop(img, (img_size, img_size))
            img.save(output_path)

def get_subgroups():

    minority_map, majority_map = {}, {}

    for i in range(10):
        for j in range(10):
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
            
            lbl2, lbl1 = entry.split('.')[0].split('_')[-1], entry.split('.')[0].split('_')[-2]

            key = (int(lbl1), int(lbl2))
            
            if key in subgroups.keys():
                subgroups[key].append(full_path)

        elif bf.isdir(full_path):
            get_subgroup_files(subgroups, full_path)

    return subgroups


def get_parent_samples_for_min_groups(maj_groups, min_groups, sample_count, same_lbl2=False):

    for (lbl1, lbl2) in min_groups:

        for i in range(sample_count):

            parent = random.choice(maj_groups[(lbl2, lbl2)]) if same_lbl2 else random.choice(maj_groups[(lbl1, lbl1)])
            
            min_groups[(lbl1, lbl2)].append(parent)


def get_parent_samples_for_maj_groups(maj_groups, min_groups, sample_count, same_lbl2=False):
    possible_parents = defaultdict(list)
    for (lbl1,lbl2), values in min_groups.items():
        possible_parents[lbl2 if same_lbl2 else lbl1].extend(values)

    for (lbl1, lbl2) in maj_groups:

        for i in range(sample_count):

            parent = random.choice(possible_parents[lbl2]) if same_lbl2 else random.choice(possible_parents[lbl1])
            
            maj_groups[(lbl1, lbl2)].append(parent)