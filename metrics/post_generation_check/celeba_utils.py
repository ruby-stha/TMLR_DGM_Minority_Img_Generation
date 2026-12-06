"""Shared helpers for the CelebA metrics: the oracles, generated files grouped by their target labels, and the real
test images. Labels are (female, hair): gender 0 male, 1 female; hair 0 black, 1 blond."""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

GROUPS = {(0, 0): "male|black", (0, 1): "male|blond", (1, 0): "female|black", (1, 1): "female|blond"}
MAJORITY = [(0, 0), (1, 1)]  # gender and hair agree
MINORITY = [(0, 1), (1, 0)]
RESOLUTION = 64
# Every generator names its files with the target labels last: ..._<female>_<hair>.png
# (cDM save_png.py: image_<i>_<female>_<hair>_<female>_<hair>.png, DiME: <index>[_<parent>]_<female>_<hair>.png)
TARGET_RE = re.compile(r"_(\d)_(\d)\.png$")


class ResNetOracle(nn.Module):

    def __init__(self, arch: str, num_classes: int, input_size: int | None = None) -> None:
        super().__init__()
        self.input_size = input_size
        self.normalize = NegOneOneToImageNet()
        self.backbone = getattr(models, arch)(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_size is not None and x.shape[-1] != self.input_size:
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bicubic", align_corners=False)
        return self.backbone(self.normalize(x))


class NegOneOneToImageNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        # (x + 1) / 2 normalised with mean and std, as one affine map
        self.register_buffer("shift", 2.0 * mean - 1.0)
        self.register_buffer("scale", 2.0 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.shift) / self.scale


def load_oracle(path: Path, device: torch.device) -> tuple[nn.Module, str]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = ResNetOracle(ckpt["arch"], len(ckpt["classes"]), ckpt["input_size"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt["task"]


@torch.no_grad()
def predict(model: nn.Module, images: torch.Tensor, batch_size: int = 256) -> np.ndarray:
    device = next(model.parameters()).device
    return torch.cat([model(images[i:i + batch_size].to(device)).argmax(1).cpu()
                      for i in range(0, len(images), batch_size)]).numpy()


def generated_groups(folder: Path) -> dict[tuple[int, int], list[str]]:
    """Generated files under folder by target (female, hair)."""
    files = {g: [] for g in GROUPS}
    for root, dirs, names in os.walk(folder, followlinks=True):
        dirs[:] = sorted(d for d in dirs if d != "source")
        for name in sorted(names):
            if m := TARGET_RE.search(name):
                files[(int(m.group(1)), int(m.group(2)))].append(os.path.join(root, name))
    return {g: f for g, f in files.items() if f}


def load_generated(path: str) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB")
        if img.size != (RESOLUTION, RESOLUTION):
            raise ValueError(f"{path} is {img.size[0]}x{img.size[1]}, expected {RESOLUTION}x{RESOLUTION}")
        return np.asarray(img, dtype=np.float32) / 127.5 - 1


def load_real(path: str) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("RGB")
        while min(*img.size) >= 2 * RESOLUTION:
            img = img.resize(tuple(x // 2 for x in img.size), resample=Image.BOX)
        scale = RESOLUTION / min(*img.size)
        img = img.resize(tuple(round(x * scale) for x in img.size), resample=Image.BICUBIC)
        arr = np.array(img)
    top, left = (arr.shape[0] - RESOLUTION) // 2, (arr.shape[1] - RESOLUTION) // 2
    return arr[top:top + RESOLUTION, left:left + RESOLUTION].astype(np.float32) / 127.5 - 1


def real_test_groups(data_dir: Path) -> dict[tuple[int, int], list[str]]:
    img_dir = data_dir / "img_align_celeba"
    part = pd.read_csv(img_dir / "list_eval_partition.csv")
    attr = pd.read_csv(img_dir / "list_attr_celeba.csv")
    attr = attr[attr["File_name"].isin(part.loc[part["partition"] == 2, "image_id"])]
    attr = attr[(attr["Blond_Hair"] == 1) | (attr["Black_Hair"] == 1)]
    files = {g: [] for g in GROUPS}
    for name, male, blond in zip(attr["File_name"], attr["Male"], attr["Blond_Hair"]):
        files[(int(male != 1), int(blond == 1))].append(str(img_dir / name))
    return files
