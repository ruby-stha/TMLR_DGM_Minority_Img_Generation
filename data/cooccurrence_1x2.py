"""Co-occurrence MNIST (1x2): 32x64 grayscale images of a left and a right digit, and the parent selection
used for counterfactual generation."""

import csv
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

N_DIGITS = 10
MAJORITY_PAIRS: tuple[tuple[int, int], ...] = ((1, 8), (3, 6), (5, 0), (7, 4), (9, 2))
PARTNER = {d: p for a, b in MAJORITY_PAIRS for d, p in ((a, b), (b, a))}
TEST_FILES = {"maj": "test_maj.csv", **{f"min_subset{i}": f"test_min_subset{i}.csv" for i in range(8)}}
CATEGORIES = ("same_digit1_change_digit2", "same_digit2_change_digit1")
# the balanced split has few majority images, so its majority parent pool also takes those of train_0.95.csv
EXTRA_MAJORITY_PARENTS = {"train_balanced.csv": "train_0.95.csv"}


class Cooccurrence1x2(Dataset):
    # Items are (image, (d1, d2), group) with group = d1 * 10 + d2. Absolute paths in the CSV are used as is.

    def __init__(self, csv_path: str, data_root: str, ip_transforms: Optional[transforms.Compose] = None,
                 preload: bool = False):
        super().__init__()
        self.data_root = data_root
        self.img_transform = ip_transforms or transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])

        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))

        self.all_paths = [os.path.join(data_root, r["path"]) for r in rows]
        self.labels = torch.tensor([[int(r["d1"]), int(r["d2"])] for r in rows], dtype=torch.float32)
        self.groups = (self.labels[:, 0] * N_DIGITS + self.labels[:, 1]).to(torch.int64)
        self.is_majority = torch.tensor([r["group"] == "maj" for r in rows])
        self.total_size = len(rows)
        self.images = torch.stack([self._load(p) for p in self.all_paths]) if preload else None
        print(f"Loaded {self.total_size} images ({int(self.is_majority.sum())} majority) from {csv_path}"
              + (" into memory" if preload else ""))

    def _load(self, path: str) -> torch.Tensor:
        return self.img_transform(Image.open(path).convert("L"))

    def __getitem__(self, index: int):
        img = self.images[index] if self.images is not None else self._load(self.all_paths[index])
        return img, self.labels[index], self.groups[index]

    def __len__(self) -> int:
        return self.total_size


def _read(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_targets(data_root: str | Path, max_per_file: int = 0) -> dict[str, list[dict]]:
    out = {}
    for name, file in TEST_FILES.items():
        rows = _read(Path(data_root) / "splits" / file)
        out[name] = rows[:max_per_file] if max_per_file else rows
    return out


def assign_parents(train_csv: str, category: str, data_root: str | Path, seed: int = 0,
                   max_per_file: int = 0) -> dict[str, list[dict]]:
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {CATEGORIES}")
    keep_left = category == "same_digit1_change_digit2"

    pools = defaultdict(list)
    train_rows = _read(Path(train_csv))
    for r in train_rows:
        d1, d2 = int(r["d1"]), int(r["d2"])
        if r["group"] == "maj":
            pools["maj", d1, d2].append(r)
        else:
            pools["min", "left", d1].append(r)
            pools["min", "right", d2].append(r)
    extra = EXTRA_MAJORITY_PARENTS.get(Path(train_csv).name)
    if extra:
        seen = {r["idx"] for r in train_rows}
        for r in _read(Path(data_root) / "splits" / extra):
            if r["group"] == "maj" and r["idx"] not in seen:
                pools["maj", int(r["d1"]), int(r["d2"])].append(r)

    rng = random.Random(f"{Path(train_csv).name}|{category}|{seed}")
    out = {}
    for name, targets in test_targets(data_root, max_per_file).items():
        rows = []
        for t in targets:
            d1, d2 = int(t["d1"]), int(t["d2"])
            if t["group"] == "min":
                key = ("maj", d1, PARTNER[d1]) if keep_left else ("maj", PARTNER[d2], d2)
            else:
                key = ("min", "left", d1) if keep_left else ("min", "right", d2)
            pool = pools[key]
            if not pool:
                raise ValueError(f"no parents for target ({d1}, {d2}) in {train_csv} ({key})")
            parent = rng.choice(pool)
            rows.append({**t, "parent_idx": parent["idx"], "parent_path": parent["path"],
                         "parent_d1": parent["d1"], "parent_d2": parent["d2"]})
        out[name] = rows
    return out
