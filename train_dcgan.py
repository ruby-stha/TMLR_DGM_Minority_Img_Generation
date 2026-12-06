"""
DCGAN training script:
- model.use_labels=True (Conditional) or False (Unconditional)
- train.use_weighting= True (naive with reweighting) or False (naive)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from datetime import datetime
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.sampler import WeightedRandomSampler

try:
    import yaml
except ImportError:  # Allows JSON configs if PyYAML is not installed.
    yaml = None

try:
    import wandb
except ImportError:
    wandb = None

from data.cmnist import CMNIST
from data.label_encoding import encode_labels
from models.dcgan_models import Discriminator, Generator


@dataclass
class DatasetConfig:
    name: str = "mimic"
    data_root: Optional[str] = None
    bias_conflict_ratio: float = 0.05
    image_size: int = 64
    in_channels: int = 3
    num_classes: int = 10

    # cooccurrence_1x2 only
    train_data_path: Optional[str] = None
    img_size: Optional[Sequence[int]] = None

    # MIMIC-only fields. They are ignored for CMNIST.
    split_filename: str = "mimic.sample.train.csv"
    parents_x: Sequence[str] = field(default_factory=lambda: ["age", "finding"])
    concat_pa: bool = False


@dataclass
class ModelConfig:
    hidden_dim: int = 100
    use_labels: bool = False
    num_label_channels: int = 0
    label_encoding: str = "raw"  # raw (as in CMNIST) or onehot


@dataclass
class TrainConfig:
    epochs: int = 100
    start_epoch: int = 0
    batch_size: int = 64
    lr_d: float = 2e-4
    lr_g: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    num_workers: int = 2
    pin_memory: bool = True
    drop_last: bool = True
    log_every: int = 10
    save_every: int = 1  # 0 disables periodic checkpoints
    save_epochs: Optional[Sequence[int]] = None  # cooccurrence_1x2: keep checkpoints at these epochs
    use_weighting: bool = False
    weighted_sampler_replacement: bool = True
    seed: Optional[int] = 42
    device: str = "auto"


@dataclass
class ExperimentConfig:
    name: str = "exp000"
    root_dir: str = "/shared/datasets/projects/TMLR/results/GAN-Exp/main_naive_gan"
    sample_subdir: str = "samples_dcgan"
    result_subdir: str = "results_dcgan"
    sample_format: str = "png"


@dataclass
class WandbConfig:
    enabled: bool = True
    project: str = "gan-training"
    entity: Optional[str] = None
    mode: Optional[str] = None


@dataclass
class Config:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)


def deep_update(base: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update a nested dictionary."""
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | os.PathLike[str]) -> Config:
    """Load a YAML or JSON config and merge it with defaults."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        if path.suffix.lower() in {".yaml", ".yml"}:
            if yaml is None:
                raise ImportError("PyYAML is required for YAML configs. Install with `pip install pyyaml` or use JSON.")
            raw = yaml.safe_load(f) or {}
        elif path.suffix.lower() == ".json":
            raw = json.load(f)
        else:
            raise ValueError(f"Unsupported config extension: {path.suffix}")

    default = asdict(Config())
    merged = deep_update(default, raw)
    return Config(
        dataset=DatasetConfig(**merged["dataset"]),
        model=ModelConfig(**merged["model"]),
        train=TrainConfig(**merged["train"]),
        experiment=ExperimentConfig(**merged["experiment"]),
        wandb=WandbConfig(**merged["wandb"]),
    )


def set_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def make_output_dirs(cfg: Config) -> Tuple[Path, Path]:
    run_name = f"{cfg.dataset.bias_conflict_ratio}"
    root_dir = Path(cfg.experiment.root_dir)
    root_dir = root_dir / run_name
    sample_dir = root_dir / cfg.experiment.sample_subdir / cfg.experiment.name
    result_dir = root_dir / cfg.experiment.result_subdir / cfg.experiment.name
    sample_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    return sample_dir, result_dir


def make_run_dir(cfg: Config, config_path: str) -> Path:
    run_dir = Path(cfg.experiment.root_dir) / f"{Path(config_path).stem}_{datetime.now():%Y%m%d_%H%M%S}"
    for sub in ("samples", "checkpoints"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, run_dir)
    print(f"Run directory: {run_dir}", flush=True)
    return run_dir


def build_dataset(cfg: Config) -> Dataset:
    name = cfg.dataset.name.lower()

    if name == "cmnist":
        data_root = cfg.dataset.data_root or f"/shared/datasets/cmnist/{cfg.dataset.bias_conflict_ratio}/train/"
        return CMNIST(data_root)

    if name == "cooccurrence_1x2":
        from data.cooccurrence_1x2 import Cooccurrence1x2
        return Cooccurrence1x2(cfg.dataset.train_data_path, cfg.dataset.data_root)

    if name == "mimic":
        import torchvision.transforms as TF
        from data.mimic import MIMIC
        from models.dcgan_models import CXRModel_Discriminator, CXRModel_Generator

        if cfg.dataset.data_root is None:
            raise ValueError("dataset.data_root must be set for MIMIC.")

        return MIMIC(
            data_dir=cfg.dataset.data_root,
            split_path=os.path.join(cfg.dataset.data_root, cfg.dataset.split_filename),
            parents_x=list(cfg.dataset.parents_x),
            concat_pa=cfg.dataset.concat_pa,
            transform=TF.Compose([
                TF.Resize((cfg.dataset.image_size, cfg.dataset.image_size), antialias=None),
                TF.ToTensor(),
            ]),
            bias_conflict_ratio=cfg.dataset.bias_conflict_ratio,
        )

    raise ValueError(f"Unsupported dataset: {cfg.dataset.name}")


def build_models(cfg: Config, device: torch.device) -> Tuple[nn.Module, nn.Module]:
    discr_in_channels = cfg.dataset.in_channels + (cfg.model.num_label_channels if cfg.model.use_labels else 0)
    gen_input_dim = cfg.model.hidden_dim + (cfg.model.num_label_channels if cfg.model.use_labels else 0)

    if cfg.dataset.name.lower() == "cmnist":
        discriminator = Discriminator(discr_in_channels).to(device)
        generator = Generator(gen_input_dim).to(device)
        return generator, discriminator

    if cfg.dataset.name.lower() == "cooccurrence_1x2":
        img_size = tuple(cfg.dataset.img_size)
        discriminator = Discriminator(discr_in_channels, img_size=img_size).to(device)
        generator = Generator(gen_input_dim, out_channels=cfg.dataset.in_channels, img_size=img_size).to(device)
        return generator, discriminator

    if cfg.dataset.name.lower() == "mimic":
        from models.dcgan_models import CXRModel_Discriminator, CXRModel_Generator

        discriminator = CXRModel_Discriminator(in_channels=discr_in_channels).to(device)
        generator = CXRModel_Generator(hidden_dim=gen_input_dim, out_channels=cfg.dataset.in_channels).to(device)
        return generator, discriminator

    raise ValueError(f"Unsupported dataset: {cfg.dataset.name}")


def unpack_labels(labels: Any, batch_size: int, device: torch.device) -> torch.Tensor:
    if isinstance(labels, (tuple, list)):
        labels = torch.stack([x.view(batch_size) for x in labels], dim=1)
    elif labels.ndim == 1:
        labels = labels.view(batch_size, 1)
    else:
        labels = labels.view(batch_size, -1)
    return labels.to(device=device, dtype=torch.float32)


def append_label_channels(images: torch.Tensor, labels: torch.Tensor, image_size: int) -> torch.Tensor:
    label_maps = labels.view(labels.size(0), labels.size(1), 1, 1).expand(-1, -1, *images.shape[-2:])
    return torch.cat([images, label_maps], dim=1)


def make_noise(batch_size: int, cfg: Config, device: torch.device, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
    noise = torch.randn(batch_size, cfg.model.hidden_dim, device=device)
    if cfg.model.use_labels:
        if labels is None:
            raise ValueError("Labels are required when model.use_labels=True.")
        noise = torch.cat([noise, labels], dim=1)
    return noise


def make_fixed_noise(cfg: Config, device: torch.device) -> torch.Tensor:
    num_samples = cfg.dataset.num_classes * cfg.dataset.num_classes
    noise = torch.randn(num_samples, cfg.model.hidden_dim, device=device)

    if not cfg.model.use_labels:
        return noise

    if cfg.model.num_label_channels != 2:
        raise ValueError("Fixed conditional grid currently assumes exactly two label channels.")

    num_classes = cfg.dataset.num_classes
    main_label = torch.arange(num_classes, device=device).view(num_classes, 1).repeat(1, num_classes)
    sup_label = torch.arange(num_classes, device=device).view(1, num_classes).repeat(num_classes, 1)
    labels = torch.stack([main_label.reshape(-1), sup_label.reshape(-1)], dim=1).float()
    return torch.cat([noise, labels], dim=1)


def make_pair_grid_inputs(cfg: Config, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    # Fixed generator input for one sample per ordered pair (row = left digit, column = right digit)
    n = cfg.dataset.num_classes
    d1, d2 = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    grid_labels = torch.stack((d1.flatten(), d2.flatten()), dim=1).float()
    noise = torch.randn(len(grid_labels), cfg.model.hidden_dim, generator=torch.Generator().manual_seed(0))
    cond = encode_labels(grid_labels, cfg.model.label_encoding, n)
    return torch.cat([noise, cond], dim=1).to(device), grid_labels


def save_pair_grid(generator: nn.Module, fixed_noise: torch.Tensor, grid_labels: torch.Tensor, sample_dir: Path, epoch: int, cfg: Config) -> None:
    from train_vae import save_labelled_pair_grid

    generator.eval()
    with torch.no_grad():
        fake = generator(fixed_noise).detach().cpu()
    fake[grid_labels[:, 0] == grid_labels[:, 1]] = -1.0
    save_labelled_pair_grid(fake, grid_labels, sample_dir / f"epoch_{epoch + 1}.{cfg.experiment.sample_format}", cfg.dataset.num_classes)


def make_dataloader(dataset: Dataset, cfg: Config) -> DataLoader:
    if not cfg.train.use_weighting:
        return DataLoader(
            dataset,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=cfg.train.num_workers,
            pin_memory=cfg.train.pin_memory,
            drop_last=cfg.train.drop_last,
        )

    if hasattr(dataset, "groups"):
        group_arr = dataset.groups
    elif hasattr(dataset, "lbl1") and hasattr(dataset, "lbl2"):
        group_arr = (dataset.lbl1 * cfg.dataset.num_classes + dataset.lbl2).to(torch.int64)
    else:
        raise AttributeError("Weighted sampling expects dataset.groups, or dataset.lbl1 and dataset.lbl2.")

    group_counts = torch.bincount(group_arr, minlength=cfg.dataset.num_classes ** 2).float()
    group_weights = torch.zeros_like(group_counts)
    nonzero = group_counts > 0
    group_weights[nonzero] = 1.0 / group_counts[nonzero]
    sample_weights = group_weights[group_arr]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=cfg.train.weighted_sampler_replacement,
    )

    return DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=cfg.train.num_workers,
        pin_memory=cfg.train.pin_memory,
        drop_last=cfg.train.drop_last,
    )


def rescale_batch(images: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Rescale a batch to [0, 1] for saving."""
    min_val = images.amin(dim=(1, 2, 3), keepdim=True)
    max_val = images.amax(dim=(1, 2, 3), keepdim=True)
    return (images - min_val) / (max_val - min_val + eps)


def train_one_epoch(
    dataloader: DataLoader,
    epoch: int,
    cfg: Config,
    generator: nn.Module,
    discriminator: nn.Module,
    g_optimizer: optim.Optimizer,
    d_optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    generator.train()
    discriminator.train()

    running = {"d_loss": 0.0, "g_loss": 0.0, "d_real": 0.0, "d_fake_before": 0.0, "d_fake_after": 0.0}
    num_batches = len(dataloader)

    for step, batch in enumerate(dataloader, start=1):
        real, labels = batch[0], batch[1]
        real = real.to(device, non_blocking=True)
        batch_size = real.size(0)
        label_tensor = None

        if cfg.model.use_labels:
            label_tensor = encode_labels(unpack_labels(labels, batch_size, device), cfg.model.label_encoding, cfg.dataset.num_classes)
            real_for_discriminator = append_label_channels(real, label_tensor, cfg.dataset.image_size)
        else:
            real_for_discriminator = real

        real_targets = torch.ones(batch_size, 1, dtype=real.dtype, device=device)
        fake_targets = torch.zeros(batch_size, 1, dtype=real.dtype, device=device)

        # -------------------------
        # Train discriminator
        # -------------------------
        d_optimizer.zero_grad(set_to_none=True)

        real_output = discriminator(real_for_discriminator)
        d_loss_real = criterion(real_output, real_targets)

        noise = make_noise(batch_size, cfg, device, label_tensor)
        fake = generator(noise)
        fake_for_discriminator = append_label_channels(fake, label_tensor, cfg.dataset.image_size) if cfg.model.use_labels else fake

        fake_output = discriminator(fake_for_discriminator.detach())
        d_loss_fake = criterion(fake_output, fake_targets)

        d_loss = d_loss_real + d_loss_fake
        d_loss.backward()
        d_optimizer.step()

        # -------------------------
        # Train generator
        # -------------------------
        g_optimizer.zero_grad(set_to_none=True)

        fake_output_for_g = discriminator(fake_for_discriminator)
        g_loss = criterion(fake_output_for_g, real_targets)
        g_loss.backward()
        g_optimizer.step()

        metrics = {
            "d_loss": d_loss.item(),
            "g_loss": g_loss.item(),
            "d_real": real_output.mean().item(),
            "d_fake_before": fake_output.mean().item(),
            "d_fake_after": fake_output_for_g.mean().item(),
        }
        for key, value in metrics.items():
            running[key] += value

        if step % cfg.train.log_every == 0 or step == num_batches:
            print(
                f"Epoch [{epoch + 1:04d}/{cfg.train.epochs:04d}] "
                f"Batch [{step:05d}/{num_batches:05d}] "
                f"D Loss: {metrics['d_loss']:.6f} | G Loss: {metrics['g_loss']:.6f} | "
                f"D(real): {metrics['d_real']:.6f} | "
                f"D(fake): {metrics['d_fake_before']:.6f}/{metrics['d_fake_after']:.6f}"
            )

    return {key: value / max(num_batches, 1) for key, value in running.items()}


def save_checkpoint(generator: nn.Module, discriminator: nn.Module, sample_dir: Path, epoch: int) -> None:
    torch.save(discriminator.state_dict(), sample_dir / f"d_epoch_{epoch}.pth")
    torch.save(generator.state_dict(), sample_dir / f"g_epoch_{epoch}.pth")


def save_samples(generator: nn.Module, fixed_noise: torch.Tensor, sample_dir: Path, epoch: int, cfg: Config) -> None:
    generator.eval()
    with torch.no_grad():
        fake = generator(fixed_noise).detach().cpu()
    out_path = sample_dir / f"epoch_{epoch + 1}.{cfg.experiment.sample_format}"
    grid = {"nrow": 10, "padding": 4, "pad_value": 1.0} if cfg.dataset.name.lower() == "cooccurrence_1x2" else {}
    torchvision.utils.save_image(rescale_batch(fake), out_path, normalize=False, **grid)


def init_wandb(cfg: Config, result_dir: Path) -> None:
    if not cfg.wandb.enabled:
        return
    if wandb is None:
        raise ImportError("wandb is enabled in config, but wandb is not installed.")

    kwargs = {
        "project": cfg.wandb.project,
        "config": asdict(cfg),
        "dir": str(result_dir),
    }
    if cfg.wandb.entity is not None:
        kwargs["entity"] = cfg.wandb.entity
    if cfg.wandb.mode is not None:
        kwargs["mode"] = cfg.wandb.mode
    wandb.init(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a configurable GAN.")
    parser.add_argument("--config", type=str, required=True, help="Path to a YAML or JSON config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.train.seed)
    device = get_device(cfg.train.device)
    cooccurrence = cfg.dataset.name.lower() == "cooccurrence_1x2"
    pair_grid = cooccurrence and cfg.model.use_labels
    if cooccurrence:
        run_dir = make_run_dir(cfg, args.config)
        sample_dir, result_dir = run_dir / "samples", run_dir / "checkpoints"
    else:
        sample_dir, result_dir = make_output_dirs(cfg)

    dataset = build_dataset(cfg)
    if cfg.model.use_labels and cfg.model.label_encoding != "raw":
        expected = dataset.labels.size(1) * cfg.dataset.num_classes
        if cfg.model.num_label_channels != expected:
            raise ValueError(f"label_encoding {cfg.model.label_encoding} needs num_label_channels: {expected}")
    dataloader = make_dataloader(dataset, cfg)
    generator, discriminator = build_models(cfg, device)

    criterion = nn.BCELoss().to(device)
    d_optimizer = optim.Adam(discriminator.parameters(), lr=cfg.train.lr_d, betas=(cfg.train.beta1, cfg.train.beta2))
    g_optimizer = optim.Adam(generator.parameters(), lr=cfg.train.lr_g, betas=(cfg.train.beta1, cfg.train.beta2))

    init_wandb(cfg, result_dir)
    if pair_grid:
        fixed_noise, grid_labels = make_pair_grid_inputs(cfg, device)
    else:
        fixed_noise = make_fixed_noise(cfg, device)

    for epoch in range(cfg.train.start_epoch, cfg.train.epochs):
        metrics = train_one_epoch(
            dataloader=dataloader,
            epoch=epoch,
            cfg=cfg,
            generator=generator,
            discriminator=discriminator,
            g_optimizer=g_optimizer,
            d_optimizer=d_optimizer,
            criterion=criterion,
            device=device,
        )

        if cfg.wandb.enabled and wandb is not None:
            wandb.log({f"train/{k}": v for k, v in metrics.items()}, step=epoch)

        if cfg.train.save_every and (epoch + 1) % cfg.train.save_every == 0:
            save_checkpoint(generator, discriminator, sample_dir, epoch)
        if cfg.train.save_epochs and (epoch + 1) in cfg.train.save_epochs:
            torch.save(generator.state_dict(), result_dir / f"gen_epoch{epoch + 1}.pth")
            torch.save(discriminator.state_dict(), result_dir / f"disc_epoch{epoch + 1}.pth")
        if pair_grid:
            save_pair_grid(generator, fixed_noise, grid_labels, sample_dir, epoch, cfg)
        else:
            save_samples(generator, fixed_noise, sample_dir, epoch, cfg)

    torch.save(discriminator.state_dict(), result_dir / "d-last.pth")
    torch.save(generator.state_dict(), result_dir / "g-last.pth")

    if cfg.wandb.enabled and wandb is not None:
        wandb.finish()


if __name__ == "__main__":
    main()
