from lightning_fabric.utilities.seed import seed_everything
import torch
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
from torchvision.utils import save_image
from data.cmnist import CMNIST
from torch.utils.data import DataLoader
import imageio
from utils.main_utils import get_config_from_file, get_data_and_model, resize_and_replace, \
                    get_subgroups, get_subgroup_files, get_parent_samples_for_min_groups, get_parent_samples_for_maj_groups

def postprocess(x):
    x = (x.permute(0, 2, 3, 1) + 1.0) * 127.5
    return x.detach().cpu().numpy()

def generate_interventional(target_lbl, latent_dim, model, device, output_dir, bid, per_subgroup_count):
    random_numbers = np.random.normal(0, 1, size=(len(target_lbl), latent_dim))
    random_zs = torch.tensor(random_numbers, device=device).float()
    z_ = torch.cat((random_zs, target_lbl), dim = 1)
    x_generated = model.decoder(z_)
    x_generated = postprocess(x_generated)
    for idx,each in enumerate(x_generated):
        imageio.imwrite(f"{output_dir}/image_{idx+bid*per_subgroup_count}_{target_lbl[idx][0]}_{target_lbl[idx][1]}.png",
            each.astype(np.uint8))


def generate_CF(generating_subgroups, sub_group, target_lbl, model, device, output_dir, bid, per_subgroup_count):
    dataset = CMNIST('', from_dataset_file=True, customized_path_list=generating_subgroups[sub_group])
    train_dl = DataLoader(dataset, shuffle=False, drop_last=True, batch_size=per_subgroup_count, num_workers= 2)
    for X, lbl1, lbl2, _, _ in train_dl:
        X = X.to(device)
        labels = torch.cat((lbl1.view(len(X), 1), lbl2.view(len(X),1)), dim = 1)
        labels = torch.tensor(labels, device=device)
        modified_real_labels = labels.view(-1, 2, 1, 1).expand(-1, -1, X.size()[2],X.size()[3])
        X = torch.cat ((X, modified_real_labels), dim=1)
        mu, _ = model.encoder (X)
        z_ = mu
        z_ = torch.cat((z_, target_lbl), dim = 1)
        x_generated = model.decoder(z_)
        x_generated = postprocess(x_generated)
        for idx,each in enumerate(x_generated):
            imageio.imwrite(f"{output_dir}/image_{idx+bid*per_subgroup_count}_{sub_group[0]}_{sub_group[1]}.png",
                each.astype(np.uint8))

def main():
    parser = argparse.ArgumentParser(description='Conditional Generation')
    parser.add_argument('--config', '-c',
                         dest="filename",
                         metavar='FILE',
                         help='path to the config file',
                         default='/home/DL_Projects/Spurious-Corr-Latent-Opt/configs/cmnist_cvae_config_generation.yaml')
    parser.add_argument('--output_dir', type=str, default="")
    parser.add_argument("--CF", default=False)
    parser.add_argument("--bias_ratio", required=True)
    parser.add_argument("--generate_for", required=True) #{majority, minority}
    parser.add_argument("--inferred_gen_category", default="same_lbl2") #{same_lbl1, same_lbl2}
    args = parser.parse_args()
    config= get_config_from_file(args)
    per_subgroup_count = 250

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _, model, _ = get_data_and_model(config, device)
    model.eval()
    
    seed = config['experiment_params']['manual_seed']
    seed_everything(seed=seed)
    if args.CF:
        args.output_dir = os.path.join(args.output_dir, args.bias_ratio, "seed_"+str(seed), args.inferred_gen_category)
    else:
        args.output_dir = os.path.join(args.output_dir, args.bias_ratio, "seed_"+str(seed), "interventional")
    os.makedirs(args.output_dir, exist_ok=True)
    
    generate_for = args.generate_for
    latent_dim = config["vae_cls_params"]["latent_dim"]

    data_dir = os.path.join(config["data_params"]["train_data_path"])
    maj_subgroup, min_subgroups = get_subgroups()
    
    if generate_for == "minority":
        if args.CF:
            maj_subgroup = get_subgroup_files(maj_subgroup, data_dir)
            if "Balanced" in data_dir:
                maj_subgroup = get_subgroup_files(maj_subgroup, "/shared/datasets/cmnist/5pct/train/")
            
            get_parent_samples_for_min_groups(maj_subgroup, 
                            min_subgroups, 
                            per_subgroup_count, 
                            same_lbl2=args.inferred_gen_category=='same_lbl2')
        generating_subgroups = min_subgroups
    elif generate_for == "majority":
        if args.CF:
            min_subgroups = get_subgroup_files(min_subgroups, data_dir)
            get_parent_samples_for_maj_groups(maj_subgroup, 
                            min_subgroups, 
                            per_subgroup_count, 
                            same_lbl2=args.inferred_gen_category=='same_lbl2')
        generating_subgroups = maj_subgroup

    with torch.no_grad():
        for bid, sub_group in enumerate(generating_subgroups.keys()):
            print(f"processing subgroup {sub_group}...")
            target_lbl = torch.tensor(sub_group).repeat(per_subgroup_count,1).to(device)
            if args.CF:
                generate_CF(generating_subgroups, sub_group, target_lbl, model, device, args.output_dir, bid, per_subgroup_count)
            else:
                generate_interventional(target_lbl, latent_dim, model, device, args.output_dir, bid, per_subgroup_count)
    resize_and_replace(args.output_dir)

if __name__ == "__main__":
    main()