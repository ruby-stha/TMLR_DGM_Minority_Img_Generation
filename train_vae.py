"""
For training VAE
- use_labels: True (Conditional) or False (Unconditional)
- In unconditional VAE, we perform latent optimization using classifier that share latent space with the VAE. So,
    we train VAE and classifiers together (add_classifier_branch=True)
"""
import os
import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from models.VAE.VAEModel.VAEMain import VAEMain
from data.dataset import MainDataset
from data.cooccurrence_1x2 import MAJORITY_PAIRS
from data.label_encoding import encode_labels
from torch.optim import AdamW
from models.loss import LossComputer
from torchvision.utils import save_image as tv_save_image
import argparse
from lightning_fabric.utilities.seed import seed_everything
import wandb
from utils.main_utils import get_config_from_file
from models.mlp import MLP
import shutil
from datetime import datetime

USE_WANDB = True


def train_log(step_no, loss_dic):
    print(f"Loss step {step_no} epochs: {loss_dic}")
    if USE_WANDB:
        wandb.log(step = step_no, data =loss_dic)

# Return (images, labels) with labels as [B, n_labels]; CMNIST yields 5 items, co-occurrence 3
def unpack_batch(batch):
    if len(batch) == 5:
        images, lbl1, lbl2, _, _ = batch
        labels = torch.cat((lbl1.view(len(images), 1), lbl2.view(len(images), 1)), dim=1)
    else:
        images, labels, _ = batch
    return images, labels


# Linear KL warm-up from 0 to beta_val over warmup_steps, against posterior collapse
def kl_beta(step, beta_val, warmup_steps):
    if warmup_steps <= 0:
        return beta_val
    return beta_val * min(1.0, step / warmup_steps)


def train(device, log_dir, n_epochs, n_classes, beta_val, optimizer, vae_model, use_labels, classifier_dic, train_loader, val_loader, test_loader, dataset_name, kl_warmup_epochs=0, label_encoding="raw", save_every_epochs=0, save_epochs=None):
    batch_runs_per_epoch = len(train_loader)
    warmup_steps = kl_warmup_epochs * batch_runs_per_epoch
    best_loss = 99999
    vae_model.train()
    
    if classifier_dic:
        lbl1_classifier = classifier_dic["lbl1_classifier"]
        lbl1_classifer_criterion = classifier_dic["lbl1_citerion"]
        lbl1_classifier.train()

        lbl2_classifier = classifier_dic["lbl2_classifier"]
        lbl2_classifer_criterion = classifier_dic["lbl2_citerion"]
        lbl2_classifier.train()
            
    for epoch in range(n_epochs):
        print(f"Epoch Started:{epoch}")
        for batch_idx, batch in enumerate(train_loader):
            optimizer.zero_grad()
            images, labels = unpack_batch(batch)
            labels = labels.to(device)
            lbl1, lbl2 = labels[:, 0], labels[:, 1]
            cond = encode_labels(labels, label_encoding, n_classes)
            modified_real_labels = cond.view(-1, cond.size(1), 1, 1).expand(-1, -1, images.size()[2],images.size()[3])

            x = images.to(device)

            if use_labels:
                x = torch.cat ((x, modified_real_labels), dim=1)
                results = vae_model.forward(x, cond)
            else:
                results = vae_model.forward(x)
            z_reparameterized = vae_model.reparameterization_trick(results[2], results[3])
            beta = kl_beta(epoch * batch_runs_per_epoch + batch_idx, beta_val, warmup_steps)
            train_loss = vae_model.loss_function(*results, beta=beta)
            train_loss['beta'] = beta
            loss = train_loss['loss']
            
            if classifier_dic:
                lbl1_gt = lbl1.long().to(device)
                lbl1_preds = lbl1_classifier (z_reparameterized)
                lbl1_cls_loss = lbl1_classifer_criterion (lbl1_preds, lbl1_gt).mean()
                train_loss['lbl1_cls_loss'] = lbl1_cls_loss

                lbl2_gt = lbl2.long().to(device)
                lbl2_preds = lbl2_classifier (z_reparameterized)
                lbl2_cls_loss = lbl2_classifer_criterion (lbl2_preds, lbl2_gt).mean()
                train_loss['lbl2_cls_loss'] = lbl2_cls_loss
                
                loss = loss + lbl1_cls_loss + lbl2_cls_loss
            
            loss.backward()
            optimizer.step()
            train_log(epoch*batch_runs_per_epoch + batch_idx, train_loss)

        vae_model.eval()
        if classifier_dic:
            lbl1_classifier.eval()
            lbl2_classifier.eval()
        
        all_valid_loss = evaluate(device, vae_model, val_loader, beta_val, epoch, use_labels, classifier_dic, label_encoding, n_classes,
                                  dataset_name)
        if all_valid_loss <= best_loss:
                print(f"Best valid loss now {all_valid_loss}")
                best_loss = all_valid_loss
                torch.save(vae_model.state_dict(), os.path.join(log_dir, "checkpoints", "vae_chkpoint_best.ckpt"))
                if classifier_dic:
                    torch.save(lbl1_classifier.state_dict(),os.path.join(log_dir, "checkpoints", "lbl1_cls_chkpoint_best.ckpt"))
                    torch.save(lbl2_classifier.state_dict(),os.path.join(log_dir, "checkpoints", "lbl2_cls_chkpoint_best.ckpt"))

        torch.save(vae_model.state_dict(),os.path.join(log_dir, "checkpoints", "vae_chkpoint_last.ckpt"))
        if (save_every_epochs and (epoch + 1) % save_every_epochs == 0) or (epoch + 1) in (save_epochs or ()):
            torch.save(vae_model.state_dict(), os.path.join(log_dir, "checkpoints", f"vae_chkpoint_epoch{epoch + 1}.ckpt"))
        if classifier_dic:
            torch.save(lbl1_classifier.state_dict(),os.path.join(log_dir, "checkpoints", "lbl1_cls_chkpoint_last.ckpt"))
            torch.save(lbl2_classifier.state_dict(),os.path.join(log_dir, "checkpoints", "lbl2_cls_chkpoint_last.ckpt"))
            lbl1_classifier.train()
            lbl2_classifier.train()
        
        # Just for viewing, is not involved in model selection.
        viz_test_images(vae_model, f"Test_Epoch_{epoch}.png", test_loader, device, log_dir, use_labels, n_classes, dataset_name, label_encoding)
        vae_model.train()

    

def majority_mask(labels, dataset_name):
    if dataset_name == "cooccurrence_1x2":
        pairs = {pair for a, b in MAJORITY_PAIRS for pair in ((a, b), (b, a))}
        return torch.tensor([tuple(row) in pairs for row in labels.tolist()], device=labels.device)
    return labels[:, 0] == labels[:, 1]


def evaluate(device, vae_model, valid_loader, beta_val, epoch, use_labels, classifier_dic, label_encoding="raw", n_classes=10,
             dataset_name=None):
    vae_model.eval()
    vae_loss_sum = 0
    batch_runs_per_epoch = len(valid_loader)
    counts = {name: {group: [0, 0] for group in ("majority", "minority")} for name in ("lbl1", "lbl2")}
    
    if classifier_dic:
        lbl1_classifier = classifier_dic["lbl1_classifier"]
        lbl1_classifer_criterion = classifier_dic["lbl1_citerion"]
        lbl1_classifier.eval()

        lbl2_classifier = classifier_dic["lbl2_classifier"]
        lbl2_classifer_criterion = classifier_dic["lbl2_citerion"]
        lbl2_classifier.eval()

    with torch.no_grad():
        for batch_idx, batch in enumerate(valid_loader):
            images, labels = unpack_batch(batch)
            labels = labels.to(device)
            lbl1, lbl2 = labels[:, 0], labels[:, 1]
            cond = encode_labels(labels, label_encoding, n_classes)
            modified_real_labels = cond.view(-1, cond.size(1), 1, 1).expand(-1, -1, images.size()[2],images.size()[3]).float()

            x = images.to(device)
            if use_labels:
                x = torch.cat ((x, modified_real_labels), dim=1)
                results = vae_model.forward(x, cond)
            else:
                results = vae_model.forward(x)
            z_reparameterized = vae_model.reparameterization_trick(results[2], results[3])
            all_vae_loss = vae_model.loss_function(*results, beta=beta_val)
            vae_valid_loss = all_vae_loss['loss']
            vae_loss_sum+=vae_valid_loss.item()

            if classifier_dic:
                lbl1_gt = lbl1.long().to(device)
                lbl1_preds = lbl1_classifier (z_reparameterized)
                lbl1_cls_loss = lbl1_classifer_criterion (lbl1_preds, lbl1_gt).mean()
                vae_loss_sum+=lbl1_cls_loss.item()
                all_vae_loss["lbl1_cls_loss"] = lbl1_cls_loss.item()

                lbl2_gt = lbl2.long().to(device)
                lbl2_preds = lbl2_classifier (z_reparameterized)
                lbl2_cls_loss = lbl2_classifer_criterion (lbl2_preds, lbl2_gt).mean()
                vae_loss_sum+=lbl2_cls_loss.item()
                all_vae_loss["lbl2_cls_loss"] = lbl2_cls_loss.item()

                is_majority = majority_mask(labels, dataset_name)
                for name, preds, gt in (("lbl1", lbl1_preds, lbl1_gt), ("lbl2", lbl2_preds, lbl2_gt)):
                    correct = preds.argmax(1) == gt
                    for group, mask in (("majority", is_majority), ("minority", ~is_majority)):
                        counts[name][group][0] += correct[mask].sum().item()
                        counts[name][group][1] += mask.sum().item()
            
            temp = "valid_loss_"
            all_vae_loss_prefixed = {temp + str(key): val for key, val in all_vae_loss.items()}
            train_log(epoch*batch_runs_per_epoch + batch_idx, all_vae_loss_prefixed)
            
    if classifier_dic:
        accuracies = {f"valid_{name}_{group}_acc": c / n if n else float("nan")
                      for name, groups in counts.items() for group, (c, n) in groups.items()}
        print(f"Epoch {epoch} latent classifier validation accuracy: "
              + ", ".join(f"{k.removeprefix('valid_')} {v:.4f}" for k, v in accuracies.items()), flush=True)
    vae_loss_avg  = vae_loss_sum / len(valid_loader)
    return vae_loss_avg


def save_images(data, save_path, nrow=10, padding=2, pad_value=0.0):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data)

    data = data.detach().cpu().float()
    if data.ndim == 3:
        data = data.unsqueeze(1)
    tv_save_image(data, save_path, nrow=nrow, normalize=True, value_range=(-1,1), padding=padding, pad_value=pad_value)


# This method takes up one batch of test data, generates the VAE decoded version of it using the
# current state of the trained VAE model, and saves the image.
def viz_test_images(model, file_name, dataloader, device, log_dir, use_labels, n_classes, dataset_name, label_encoding="raw"):
    if dataset_name == "cooccurrence_1x2":
        viz_pair_grid(model, file_name, dataloader.dataset, device, log_dir, use_labels, n_classes, label_encoding)
        return

    test_input_, test_lbl1, test_lbl2, _, _ = next(iter(dataloader))
    test_input_ = test_input_.to(device)
    random_numbers = np.random.normal(0, 1, size=(100, model.latent_dim))
    random_zs = torch.tensor(random_numbers).float().to(test_input_.device)

    if use_labels:
        test_labels = torch.cat((test_lbl1.view(len(test_input_), 1), test_lbl2.view(len(test_input_),1)), dim = 1)
        test_labels = torch.tensor(test_labels, device=device)
        modified_real_labels = test_labels.view(-1, 2, 1, 1).expand(-1, -1, test_input_.size()[2], test_input_.size()[3])
        test_input = torch.cat ((test_input_, modified_real_labels), dim=1)
        recons = model.generate(test_input, test_labels)

        lbl2 = torch.linspace(0, n_classes-1, n_classes, device=device).view(1,n_classes)
        lbl2 = torch.repeat_interleave(lbl2, n_classes, 0)
        lbl1 = torch.linspace(0, n_classes-1, n_classes, device=device).view(n_classes,1)
        lbl1 = torch.repeat_interleave(lbl1, n_classes, 1)
        labels_eval = torch.cat((lbl1.view(n_classes*n_classes,1), lbl2.view(n_classes*n_classes,1)), dim=1)
        random_zs = torch.cat((random_zs, labels_eval), dim = 1)
        
        gen_labels = []
        for i in range (len(random_zs)):
            gen_labels.append (f"{labels_eval[i][0]}_{labels_eval[i][1]}")
    else:
        recons = model.generate(test_input_)
        
    gen_imgs = model.decoder(random_zs)
    
    save_images(gen_imgs.cpu().data, os.path.join(log_dir, "GenImages", file_name))    
    save_images(test_input_.cpu().data, os.path.join(log_dir, "TestInputs", file_name))
    save_images(recons.cpu().data, os.path.join(log_dir, "TestReconstructions", file_name))


# Draw the pair grid with the requested (d1, d2) above each cell; majority pairs in bold
def save_labelled_pair_grid(images, labels, save_path, n_classes):
    majority = {pair for a, b in MAJORITY_PAIRS for pair in ((a, b), (b, a))}
    fig, axes = plt.subplots(n_classes, n_classes, figsize=(1.3 * n_classes, 0.8 * n_classes))
    for ax, img, (d1, d2) in zip(axes.flat, images, labels.long().tolist()):
        ax.axis("off")
        if d1 == d2:
            continue
        ax.imshow(img.squeeze(0).numpy(), cmap="gray", vmin=-1, vmax=1)
        ax.set_title(f"({d1}, {d2})", fontsize=8, pad=2, fontweight="bold" if (d1, d2) in majority else "normal")
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.2)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=100)
    plt.close(fig)


# One cell per ordered pair (row = left digit, column = right digit); z is fixed across epochs
def viz_pair_grid(model, file_name, dataset, device, log_dir, use_labels, n_classes, label_encoding="raw"):
    d1, d2 = torch.meshgrid(torch.arange(n_classes), torch.arange(n_classes), indexing="ij")
    grid_labels = torch.stack((d1.flatten(), d2.flatten()), dim=1).float().to(device)
    blank = grid_labels[:, 0] == grid_labels[:, 1]
    z = torch.randn(len(grid_labels), model.latent_dim, generator=torch.Generator().manual_seed(0)).to(device)

    first_idx = {}
    for i, g in enumerate(dataset.groups.tolist()):
        first_idx.setdefault(g, i)
    test_input_ = torch.full((len(grid_labels), *dataset[0][0].shape), -1.0)
    for g, i in first_idx.items():
        test_input_[g] = dataset[i][0]
    test_input_ = test_input_.to(device)

    with torch.no_grad():
        if use_labels:
            cond = encode_labels(grid_labels, label_encoding, n_classes)
            modified_real_labels = cond.view(-1, cond.size(1), 1, 1).expand(-1, -1, test_input_.size(2), test_input_.size(3))
            recons = model.generate(torch.cat((test_input_, modified_real_labels), dim=1), cond)
            gen_imgs = model.decoder(torch.cat((z, cond), dim=1))
        else:
            recons = model.generate(test_input_)
            gen_imgs = model.decoder(z)

    missing = torch.tensor([g not in first_idx for g in range(len(grid_labels))], device=device)
    samples = gen_imgs.clone()
    gen_imgs[blank] = -1.0
    recons[missing] = -1.0
    if use_labels:
        save_labelled_pair_grid(gen_imgs.cpu(), grid_labels.cpu(), os.path.join(log_dir, "GenImages", file_name), n_classes)
        grid = {}
    else:
        grid = {"padding": 4, "pad_value": 1.0}
        save_images(samples.cpu(), os.path.join(log_dir, "GenImages", file_name), nrow=n_classes, **grid)
    save_images(test_input_.cpu(), os.path.join(log_dir, "TestInputs", file_name), nrow=n_classes, **grid)
    save_images(recons.cpu(), os.path.join(log_dir, "TestReconstructions", file_name), nrow=n_classes, **grid)


def main():
    parser = argparse.ArgumentParser(description='Training and Evaluating the VAE Model')
    parser.add_argument('--config', '-c',
                         dest="filename",
                         metavar='FILE',
                         help='path to the config file',
                         default='run_config.yaml')
    
    args = parser.parse_args()
    config= get_config_from_file(args)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Device:::", device)
    
    global USE_WANDB
    log_params = config["log_params"]
    USE_WANDB = log_params.get("use_wandb", True)
    if USE_WANDB:
        wandb.init(project="train_vae", config=config['experiment_params'], dir=log_params["dir"])
        run_dir = Path(wandb.run.dir)
    else:
        run_dir = Path(log_params["dir"], log_params["name"], f"{Path(args.filename).stem}_{datetime.now():%Y%m%d_%H%M%S}")
    for sub in ("TestInputs", "TestReconstructions", "GenImages", "checkpoints"):
        (run_dir / sub).mkdir(exist_ok=True, parents=True)
    print("Run directory:", run_dir)

    shutil.copy (args.filename , run_dir)
    experiment_params = config['experiment_params']

    # For reproducibility
    seed_everything(experiment_params['manual_seed'])

    use_labels = config["vae_cls_params"]["use_labels"]
    add_classifier = config["vae_cls_params"]["add_classifier_branch"]
    latent_dim = config['vae_cls_params']['latent_dim']
    beta_val = experiment_params['beta_val']
    vae_model = VAEMain(**config['vae_cls_params']).to(device)
    
    dataset_name = config["data_params"]["dataset_name"]
    n_classes = config['data_params']['n_classes']
    data = MainDataset(**config["data_params"])
    data.setup()
    label_encoding = config["vae_cls_params"].get("label_encoding", "raw")
    if label_encoding != "raw":
        expected = data.train_dataset.labels.size(1) * n_classes
        if config["vae_cls_params"]["n_labels"] != expected:
            raise ValueError(f"label_encoding {label_encoding} needs n_labels: {expected}")
    train_loader = data.train_dataloader()
    val_loader = data.val_dataloader()
    test_loader = data.test_dataloader()

    n_epochs =  config['trainer_params']['max_epochs']
    parameters =  [] 
    parameters.extend(vae_model.parameters())
    
    classifier_dic = None
    if add_classifier:
        classifier_dic = {}

        classifier_dic["lbl1_classifier"] = MLP (latent_dim, n_classes).to(device)
        classifier_dic["lbl1_citerion"] = torch.nn.CrossEntropyLoss(reduction='none')

        classifier_dic["lbl2_classifier"] = MLP (latent_dim, n_classes).to(device)
        classifier_dic["lbl2_citerion"] = torch.nn.CrossEntropyLoss(reduction='none')
        
        parameters.extend(classifier_dic["lbl1_classifier"].parameters())
        parameters.extend(classifier_dic["lbl2_classifier"].parameters())
    
    optimizer = AdamW(parameters, lr=experiment_params['LR'], weight_decay=experiment_params['WD'])
    shutil.copy (f"data/{dataset_name}.py" , run_dir)

    train(device, str(run_dir), n_epochs, n_classes, beta_val, optimizer, vae_model, use_labels, classifier_dic, train_loader, val_loader, test_loader, dataset_name,
          experiment_params.get('kl_warmup_epochs', 0), label_encoding, config['trainer_params'].get('save_every_epochs', 0),
          config['trainer_params'].get('save_epochs'))

if __name__ == "__main__":
    main()