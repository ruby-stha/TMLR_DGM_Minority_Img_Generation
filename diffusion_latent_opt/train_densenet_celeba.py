"""
Train a DenseNet-121 classifier that guides the unconditional diffusion model on CelebA: one 2-class softmax network
per label (--task hair or --task gender).
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from core.classifier.densenet import CELEBA_LABELS, TASK_LABEL, ClassificationModel
from core.image_datasets_two_cls import CELEBA_DATASETS, CelebA, GeneratedCelebA

# Subgroup index Female * 2 + Hair_Color, as in CelebA.
SUBGROUPS = ("male|black", "male|blond", "female|black", "female|blond")


def subgroup_index(labels: np.ndarray | torch.Tensor):
    return labels[:, 1] * 2 + labels[:, 0]


def make_loader(dataset: CelebA | ConcatDataset, batch_size: int, train: bool, balanced: bool = False) -> DataLoader:
    sampler = None
    if balanced:
        group = subgroup_index(dataset.all_attr)
        weights = 1.0 / np.bincount(group, minlength=len(SUBGROUPS))[group]
        sampler = WeightedRandomSampler(weights.tolist(), len(weights), replacement=True)
    return DataLoader(dataset, batch_size=batch_size, shuffle=train and sampler is None, sampler=sampler,
                      num_workers=5, pin_memory=True, drop_last=train)


@torch.no_grad()
def evaluate(model: ClassificationModel, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    label = TASK_LABEL[model.task]
    col = CELEBA_LABELS.index(label)
    total_loss, preds, labels = 0.0, [], []
    for x, cond in loader:
        logits = model(x.to(device))
        total_loss += F.cross_entropy(logits, cond["y"][:, col].to(device), reduction="sum").item()
        preds.append(logits.argmax(dim=1).cpu())
        labels.append(cond["y"])
    preds, labels = torch.cat(preds), torch.cat(labels)
    correct = preds == labels[:, col]
    group = subgroup_index(labels)

    metrics = {"loss": total_loss / len(correct), f"acc_{label}": correct.float().mean().item()}
    for g, gname in enumerate(SUBGROUPS):
        in_group = group == g
        metrics[f"n_{gname}"] = int(in_group.sum())
        metrics[f"acc_{label}_{gname}"] = correct[in_group].float().mean().item()
    return metrics


def summary(metrics: dict[str, float]) -> str:
    return ", ".join(f"{k} {v:.4f}" for k, v in metrics.items() if k in (
        "loss", "acc_Hair_Color", "acc_Female", "acc_Female_male|blond", "acc_Hair_Color_male|blond"))


def save_checkpoint(model: ClassificationModel, path: Path, epoch: int, args: argparse.Namespace):
    torch.save({"feat_extract": model.feat_extract.state_dict(), "classifier": model.classifier.state_dict(),
                "input_size": model.input_size, "task": model.task, "activation": model.activation,
                "softplus_beta": model.softplus_beta, "epoch": epoch, "args": vars(args)}, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", choices=CELEBA_DATASETS, required=True)
    parser.add_argument("--task", choices=tuple(TASK_LABEL), required=True)
    parser.add_argument("--balanced_sampling", action="store_true",
                        help="draw the four gender x hair subgroups equally often")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.5)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--input_size", type=int, default=224,
                        help="upsample the image_size images to this size inside the classifier")
    parser.add_argument("--activation", choices=("relu", "softplus"), default="softplus",
                        help="softplus replaces every ReLU in DenseNet for smoother input gradients")
    parser.add_argument("--softplus_beta", type=float, default=10.0)
    parser.add_argument("--noise_std", type=float, default=1.0,
                        help="training images get Gaussian noise with a standard deviation drawn uniformly from "
                             "[0, noise_std] per image ([-1, 1] scale); evaluation stays on clean images")
    parser.add_argument("--select_metric", choices=("loss", "acc_Female_male|blond"), default="loss",
                        help="validation metric that picks best.pt: lowest loss, or highest gender accuracy on "
                             "blond males (ties go to the lower validation loss)")
    parser.add_argument("--aug_csv", default=None,
                        help="CSV (path, female, hair) of generated images added to the training split only, for the "
                             "augmentation efficacy; validation and test stay real")
    args = parser.parse_args()
    print(args)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    out = Path(args.output_path)
    out.mkdir(parents=True, exist_ok=True)

    splits = {split: CelebA(args.data_dir, args.dataset_name, args.image_size, split, class_cond=True)
              for split in ("train", "val", "test")}
    train_set = splits["train"]
    if args.aug_csv:
        if args.balanced_sampling:
            raise ValueError("--aug_csv and --balanced_sampling together are not supported")
        generated = GeneratedCelebA(args.aug_csv, args.image_size)
        train_set = ConcatDataset([splits["train"], generated])
        counts = np.bincount(subgroup_index(np.concatenate([splits["train"].all_attr, generated.all_attr])),
                             minlength=len(SUBGROUPS))
        print("training subgroups, real + generated:", dict(zip(SUBGROUPS, counts.tolist())))
    train_loader = make_loader(train_set, args.batch_size, train=True, balanced=args.balanced_sampling)
    val_loader = make_loader(splits["val"], args.batch_size, train=False)
    col = CELEBA_LABELS.index(TASK_LABEL[args.task])

    model = ClassificationModel(task=args.task, pretrained=True, input_size=args.input_size,
                                activation=args.activation, softplus_beta=args.softplus_beta).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))

    best_key = None
    with open(out / "metrics.csv", "w", newline="") as f:
        writer = None
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_loss, n_seen = 0.0, 0
            for x, cond in train_loader:
                x, y = x.to(device), cond["y"].to(device)
                flip = torch.rand(x.size(0), device=device) < 0.5
                x = torch.where(flip[:, None, None, None], x.flip(3), x)
                if args.noise_std > 0:
                    std = torch.rand(x.size(0), 1, 1, 1, device=device) * args.noise_std
                    x = x + std * torch.randn_like(x)
                loss = F.cross_entropy(model(x), y[:, col].long())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                train_loss += loss.item() * x.size(0)
                n_seen += x.size(0)

            val = evaluate(model, val_loader, device)
            row = {"epoch": epoch, "train_loss": train_loss / n_seen, **{f"val_{k}": v for k, v in val.items()}}
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"epoch {epoch}: train loss {row['train_loss']:.4f}, val: {summary(val)}", flush=True)

            # larger key is better
            key = (-val["loss"],) if args.select_metric == "loss" else (val[args.select_metric], -val["loss"])
            if best_key is None or key > best_key:
                best_key = key
                save_checkpoint(model, out / "best.pt", epoch, args)
        save_checkpoint(model, out / "last.pt", args.epochs, args)

    test_loader = make_loader(splits["test"], args.batch_size, train=False)
    for name in ("best", "last"):
        model = ClassificationModel(pretrained=False, path_to_weights=out / f"{name}.pt").to(device)
        test = evaluate(model, test_loader, device)
        test["epoch"] = torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True)["epoch"]
        (out / f"test_metrics_{name}.json").write_text(json.dumps(test, indent=2))
        print(f"test, {name}.pt: {summary(test)}")


if __name__ == "__main__":
    main()
