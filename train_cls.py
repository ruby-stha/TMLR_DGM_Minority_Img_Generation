"""
Code to train classifiers used for GAN's latent optimization (non-shared space) or oracle classifiers
"""
import os
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from models.VAE.VAEModel.VAEMain import VAEMain
from data.dataset import MainDataset
from models.mlp import MLP
from torch.optim import AdamW, SGD
from models.loss import LossComputer
from lightning_fabric.utilities.seed import seed_everything
import wandb
import argparse
from utils.main_utils import get_config_from_file
from torchvision import transforms as T
import time
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import shutil
from datetime import datetime
from data.cooccurrence_1x2 import MAJORITY_PAIRS, N_DIGITS

USE_WANDB = True


def train_log(step_no, loss_dic):
    if USE_WANDB:
        wandb.log(step = step_no, data =loss_dic)
    print(f"Loss step {step_no} epochs: {loss_dic}")


def unpack_batch(batch, dataset_name):
    # Returns (images, lbl1, lbl2, lbl1_grp, lbl2_grp) for batches
    if dataset_name == "cooccurrence_1x2":
        images, labels, group = batch
        return images, labels[:, 0], labels[:, 1], group, group
    return batch


def majority_group_mask(dataset_name, n_groups, device):
    # CMNIST groups 0-9 (lbl1 == lbl2), or the co-occurrence groups of a majority pair
    mask = torch.zeros(n_groups, dtype=torch.bool, device=device)
    if dataset_name == "cooccurrence_1x2":
        for a, b in MAJORITY_PAIRS:
            mask[a * N_DIGITS + b] = True
            mask[b * N_DIGITS + a] = True
    else:
        mask[:10] = True
    return mask


def majority_minority_acc(loss_computer, majority_mask):
    correct = loss_computer.avg_group_acc * loss_computer.processed_data_counts
    counts = loss_computer.processed_data_counts
    majority_acc = (correct[majority_mask].sum() / counts[majority_mask].sum()).item()
    minority_acc = (correct[~majority_mask].sum() / counts[~majority_mask].sum()).item()
    return majority_acc, minority_acc

def cls_loss(outputs, lbl1, lbl2, lbl1_grp, lbl2_grp, loss_computer, training_mode):
    if training_mode == "lbl1":
        return loss_computer.loss(outputs, lbl1.long(), lbl1_grp.long())
    if training_mode == "lbl2":
        return loss_computer.loss(outputs, lbl2.long(), lbl2_grp.long())
    raise ValueError(f"unknown training_mode {training_mode}")


def train(device, log_dir, n_epochs, beta_val, optimizer, vae_model, cls_model,
        train_loader, val_loader, test_loader,
        train_loss_computer, val_loss_computer, training_mode="lbl1", use_weigting=False,
        dataset_name="cmnist", majority_mask=None, use_relu=True):
    batch_runs_per_epoch = len(train_loader)
    best_loss = 1000
    
    vae_model.train()
    cls_model.train()
        
    loss_cls = 0
    
    for epoch in range(n_epochs):
        print(f"Epoch Started:{epoch}")
        overall_loss_sum = 0
        t1 = time.time()
        for batch_idx, batch in enumerate(train_loader):
            images, lbl1, lbl2, lbl1_grp, lbl2_grp = unpack_batch(batch, dataset_name)
            optimizer.zero_grad()
            x = images.to(device)

            lbl1 = lbl1.to(device) 
            lbl1_grp = lbl1_grp.to(device)

            lbl2 = lbl2.to(device) 
            lbl2_grp = lbl2_grp.to(device)
            
            encodings, _ = vae_model.encoder(x)
            outputs = cls_model(encodings, use_relu=use_relu)

            loss_cls = cls_loss(outputs, lbl1, lbl2, lbl1_grp, lbl2_grp, train_loss_computer, training_mode)

            loss_cls.backward() 
            optimizer.step()
            overall_loss_sum += loss_cls.item()
            
        loss_dic = {"train_cls_loss" : overall_loss_sum/len(train_loader)}
        
        train_log(epoch, loss_dic)
            
        vae_model.eval()
        cls_model.eval()
        all_valid_loss = evaluate(device, vae_model, cls_model, val_loader, beta_val, val_loss_computer,
                                epoch, training_mode, dataset_name, majority_mask, use_relu)
            
        if all_valid_loss <= best_loss:
            print(f"Best valid loss now {all_valid_loss}")
            best_loss = all_valid_loss
            torch.save(vae_model.state_dict(),os.path.join(log_dir, "checkpoints", "vae_chkpoint_best.ckpt"))
            torch.save(cls_model.state_dict(),os.path.join(log_dir, "checkpoints", "cls_chkpoint_best.ckpt"))

        torch.save(vae_model.state_dict(),os.path.join(log_dir, "checkpoints", "vae_chkpoint_last.ckpt"))
        torch.save(cls_model.state_dict(),os.path.join(log_dir, "checkpoints", "cls_chkpoint_last.ckpt"))

        vae_model.train()
        cls_model.train()
        
        t2 = time.time()
        print ("Epoch time:", t2 - t1)
        
    

def evaluate(device, vae_model, cls_model, valid_loader, beta_val, val_loss_computer, epoch, training_mode="lbl1",
             dataset_name="cmnist", majority_mask=None, use_relu=True):

    vae_model.eval()
    cls_model.eval()

    cls_loss_sum = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(valid_loader):
            images, lbl1, lbl2, lbl1_grp, lbl2_grp = unpack_batch(batch, dataset_name)
            x = images.to(device)
            lbl1 = lbl1.to(device) 
            lbl1_grp = lbl1_grp.to(device)

            lbl2 = lbl2.to(device) 
            lbl2_grp = lbl2_grp.to(device)
            
            encodings, _ = vae_model.encoder(x)
            outputs = cls_model(encodings, use_relu=use_relu)

            loss_cls = cls_loss(outputs, lbl1, lbl2, lbl1_grp, lbl2_grp, val_loss_computer, training_mode)
            
            cls_loss_sum += loss_cls.item()

    cls_loss_sum /= len(valid_loader)
    majority_acc, minority_acc = majority_minority_acc(val_loss_computer, majority_mask)
            
    val_loss_computer.reset_stats()
    train_log(epoch, {"valid_cls_loss" : cls_loss_sum,
                      "valid_majority_acc": majority_acc,
                      "valid_minority_acc": minority_acc})
    return  cls_loss_sum


def rescale(image):
    return (image - image.min()) / (image.max() - image.min())


def main():
    
    parser = argparse.ArgumentParser(description='Training and Evaluating the VAE Model')
    parser.add_argument('--config', '-c',
                         dest="filename",
                         metavar='FILE',
                         help='path to the config file',
                         default='run_config.yaml')
    parser.add_argument("--resume_training", action="store_true")
    
    args = parser.parse_args()
    config= get_config_from_file(args)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Device:::", device)

    config['experiment_params']["train_data_path"] = config["data_params"]["train_data_path"]
    global USE_WANDB
    USE_WANDB = config["log_params"].get("use_wandb", True)
    if USE_WANDB:
        wandb.init(project="classifier-training",
                config=config['experiment_params'],
                dir=config["log_params"]["dir"]
        )
        log_dir = wandb.run.dir
    else:
        run_name = f"{Path(args.filename).stem}_{datetime.now():%Y%m%d_%H%M%S}"
        log_dir = os.path.join(config["log_params"]["dir"], config["log_params"]["name"], run_name)
    Path(f"{log_dir}/checkpoints").mkdir(exist_ok=True, parents=True)
    shutil.copy (args.filename , log_dir)
    print("Run directory:", log_dir)

    exp_config = config['experiment_params']

    # For reproducibility
    seed_everything(exp_config['manual_seed'])
    
    data = MainDataset(**config["data_params"])
    data.setup()
    train_loader = data.train_dataloader()
    val_loader = data.val_dataloader()
    test_loader = data.test_dataloader()

    n_classes = config['vae_cls_params']['n_classes']
    n_groups = config['vae_cls_params']['n_groups']
    latent_dim = config['vae_cls_params']['latent_dim']

    # just for using the encoder here as the representation layer of classifier
    vae_model = VAEMain(**config['vae_cls_params']).to(device)
    training_mode = config['experiment_params']['training_mode']
    cls_model = MLP(latent_dim, n_classes, noise_std=config['vae_cls_params'].get('cls_noise_std', 0.1)).to(device)
    
    cls_vae_params = []
    cls_vae_params.extend(vae_model.encoder.parameters())
    cls_vae_params.extend(cls_model.parameters())
    
    optimizer = AdamW(cls_vae_params, lr=exp_config['LR'], weight_decay=exp_config['WD'])

    beta_val = exp_config['beta_val']
    n_epochs =  config['trainer_params']['max_epochs']
    
    criterion = torch.nn.CrossEntropyLoss(reduction='none')
    train_loss_computer = LossComputer(
        criterion,
        n_groups=n_groups,
        alpha=0,
        gamma=0,
        adj=None,
        step_size=0,
        normalize_loss=False,
        btl=False,
        min_var_weight=0)
    val_loss_computer = LossComputer(
        criterion,
        n_groups=n_groups,
        step_size=0,
        alpha=0)
    
    if args.resume_training:
        ckpt_path = config["test_checkpoints"]["vae"]
        model = torch.load(ckpt_path)
        vae_model.load_state_dict(model)
        
        cls_path=config['test_checkpoints']['main_cls']
        cls_model.load_state_dict(torch.load(cls_path))
    
    dataset_name = config['data_params']['dataset_name']
    majority_mask = majority_group_mask(dataset_name, n_groups, device)
    train(device, log_dir, n_epochs, beta_val, optimizer, vae_model, cls_model, 
            train_loader, val_loader, test_loader, train_loss_computer, val_loss_computer, training_mode,
            dataset_name=dataset_name, majority_mask=majority_mask,
            use_relu=config['vae_cls_params'].get('cls_use_relu', True))

if __name__ == "__main__":
    main()