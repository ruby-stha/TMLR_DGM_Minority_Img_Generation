import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image
import blobfile as bf
from mpi4py import MPI
import numpy as np
import pandas as pd
import torch as th
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

CELEBA_DATASETS = ("celeba", "celeba_reduced_1", "celeba_reduced_2")


def load_data(
    *, data_dir, batch_size, image_size, class_cond=False, deterministic=False, oversample=False, img_channels=3,
    dataset_name=None
):
    if not data_dir:
        raise ValueError("unspecified data directory")
    if dataset_name == "cooccurrence_1x2":
        yield from _load_cooccurrence_1x2(data_dir, batch_size, class_cond, oversample)
    if dataset_name in CELEBA_DATASETS:
        yield from _load_celeba(data_dir, dataset_name, batch_size, image_size, class_cond, oversample)
    all_files = _list_image_files_recursively(data_dir)
    classes = None
    class_counts = {}
    weights = None

    print("Oversampling Enabled: {0}".format(oversample))

    if class_cond:
        classes = []
        for path in all_files:
            attrs = (bf.basename(path).split(".")[0].split("_")[-1], bf.basename(path).split(".")[0].split("_")[-2])
            classes.append(attrs)
            class_counts[attrs] = 1 + class_counts.get(attrs, 0)

        if oversample:
            weights = []

            for path in all_files:

                attrs = (bf.basename(path).split(".")[0].split("_")[-1], bf.basename(path).split(".")[0].split("_")[-2])
                
                weights.append(1/float(class_counts[attrs]))

    if img_channels == 1:    
        dataset = ImageDatasetGray(
            image_size,
            all_files,
            classes=classes,
            shard=MPI.COMM_WORLD.Get_rank(),
            num_shards=MPI.COMM_WORLD.Get_size(),
        )
    else:
        dataset = ImageDataset(
            image_size,
            all_files,
            classes=classes,
            shard=MPI.COMM_WORLD.Get_rank(),
            num_shards=MPI.COMM_WORLD.Get_size(),
        )
    if deterministic:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=1, drop_last=True
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=1, drop_last=True
        )

    if oversample:

        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=1, drop_last=True, sampler=sampler
        )

    while True:
        yield from loader


def _load_cooccurrence_1x2(csv_path, batch_size, class_cond, oversample):
    dataset = Cooccurrence1x2(csv_path, class_cond=class_cond, shard=MPI.COMM_WORLD.Get_rank(),
                              num_shards=MPI.COMM_WORLD.Get_size())
    print(f"Loaded {len(dataset)} images from {csv_path}. Oversampling Enabled: {oversample}")
    if oversample:
        # one group per ordered pair (d1, d2), as use_weighting does for the cVAE and cGAN
        counts = np.bincount(dataset.groups, minlength=100)
        sampler = WeightedRandomSampler((1.0 / counts[dataset.groups]).tolist(), len(dataset), replacement=True)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=1, drop_last=False, sampler=sampler)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=1, drop_last=True)
    while True:
        yield from loader


def _load_celeba(data_dir, dataset_name, batch_size, image_size, class_cond, oversample):
    paths, labels = celeba_split(data_dir, dataset_name, "train")
    rank, size = MPI.COMM_WORLD.Get_rank(), MPI.COMM_WORLD.Get_size()
    paths, labels = paths[rank::size], labels[rank::size]
    dataset = ImageDataset(image_size, paths, classes=labels if class_cond else None)
    print(f"Loaded {len(dataset)} images of {dataset_name}. Oversampling Enabled: {oversample}")
    if oversample:
        groups = th.from_numpy(labels[:, 1] * 2 + labels[:, 0])
        weights = (1.0 / th.bincount(groups, minlength=4).float())[groups]
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=1, drop_last=False, sampler=sampler)
    else:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=1, drop_last=True)
    while True:
        yield from loader


def celeba_split(data_dir: str, dataset_name: str, partition: str = "train") -> tuple[list[str], np.ndarray]:
    """Image paths and labels y = [Hair_Color, Female] of CelebA restricted to blond or black hair.

    Hair_Color is 1 for blond and 0 for black. Male is inverted to Female so that the majority subgroups are
    (0, 0) and (1, 1) and the minority ones (0, 1) and (1, 0), as in CMNIST and MIMIC. In the training split,
    celeba_reduced_1 cuts the female-black subgroup to the size of the male-blond one and celeba_reduced_2
    cuts both minority subgroups to 650 images.
    """
    if dataset_name not in CELEBA_DATASETS:
        raise ValueError(f"Unknown CelebA variant {dataset_name!r}")
    img_dir = os.path.join(data_dir, "img_align_celeba")
    df_partition = pd.read_csv(os.path.join(img_dir, "list_eval_partition.csv"))
    df = pd.read_csv(os.path.join(img_dir, "list_attr_celeba.csv"))
    split_idx = ["train", "val", "test"].index(partition)
    df = df[df["File_name"].isin(df_partition.loc[df_partition["partition"] == split_idx, "image_id"])].copy()
    numeric_cols = df.select_dtypes(include="number").columns
    df[numeric_cols] = (df[numeric_cols] == 1).astype(int)
    df["Female"] = 1 - df["Male"]
    df = df[(df["Blond_Hair"] == 1) | (df["Black_Hair"] == 1)].copy()
    df["Hair_Color"] = df["Blond_Hair"]

    group = df["Female"] * 2 + df["Hair_Color"]
    if partition == "train" and dataset_name != "celeba":
        shuffled = [df[group == g].sample(frac=1, random_state=55) for g in range(4)]
        n_minority = 650 if dataset_name == "celeba_reduced_2" else len(shuffled[1])
        df = pd.concat([shuffled[0], shuffled[1][:n_minority], shuffled[2][:n_minority], shuffled[3]])
        group = df["Female"] * 2 + df["Hair_Color"]
    print(f"CelebA {dataset_name} ({partition}): {len(df)} images, "
          f"subgroup counts (Female * 2 + Hair_Color) = {group.value_counts().sort_index().tolist()}")
    paths = [os.path.join(img_dir, name) for name in df["File_name"]]
    return paths, df[["Hair_Color", "Female"]].to_numpy(dtype=np.int64)


def _list_image_files_recursively(data_dir):
    results = []
    for entry in sorted(bf.listdir(data_dir)):
        full_path = bf.join(data_dir, entry)
        ext = entry.split(".")[-1]
        if "." in entry and ext.lower() in ["jpg", "jpeg", "png", "gif"]:
            results.append(full_path)
        elif bf.isdir(full_path):
            results.extend(_list_image_files_recursively(full_path))
    return results


class ImageDataset(Dataset):
    def __init__(self, resolution, image_paths, classes=None, shard=0, num_shards=1):
        super().__init__()
        self.resolution = resolution
        self.local_images = image_paths[shard:][::num_shards]
        self.local_classes = None if classes is None else classes[shard:][::num_shards]

    def __len__(self):
        return len(self.local_images)

    def __getitem__(self, idx):
        path = self.local_images[idx]
        with bf.BlobFile(path, "rb") as f:
            pil_image = Image.open(f)
            pil_image.load()

        # We are not on a new enough PIL to support the `reducing_gap`
        # argument, which uses BOX downsampling at powers of two first.
        # Thus, we do it by hand to improve downsample quality.
        while min(*pil_image.size) >= 2 * self.resolution:
            pil_image = pil_image.resize(
                tuple(x // 2 for x in pil_image.size), resample=Image.BOX
            )

        scale = self.resolution / min(*pil_image.size)
        pil_image = pil_image.resize(
            tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
        )

        arr = np.array(pil_image.convert("RGB"))
        crop_y = (arr.shape[0] - self.resolution) // 2
        crop_x = (arr.shape[1] - self.resolution) // 2
        arr = arr[crop_y : crop_y + self.resolution, crop_x : crop_x + self.resolution]
        arr = arr.astype(np.float32) / 127.5 - 1

        out_dict = {}
        if self.local_classes is not None:
            out_dict["y"] = np.array(self.local_classes[idx], dtype=np.int64)
        return np.transpose(arr, [2, 0, 1]), out_dict

class ImageDatasetGray(Dataset):
    def __init__(self, resolution, image_paths, classes=None, shard=0, num_shards=1):
        super().__init__()
        self.resolution = resolution
        self.local_images = image_paths[shard:][::num_shards]
        self.local_classes = None if classes is None else classes[shard:][::num_shards]

    def __len__(self):
        return len(self.local_images)

    def __getitem__(self, idx):
        path = self.local_images[idx]
        with bf.BlobFile(path, "rb") as f:
            pil_image = Image.open(f).convert("L")
            pil_image.load()

        # We are not on a new enough PIL to support the `reducing_gap`
        # argument, which uses BOX downsampling at powers of two first.
        # Thus, we do it by hand to improve downsample quality.
        while min(*pil_image.size) >= 2 * self.resolution:
            pil_image = pil_image.resize(
                tuple(x // 2 for x in pil_image.size), resample=Image.BOX
            )

        scale = self.resolution / min(*pil_image.size)
        pil_image = pil_image.resize(
            tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
        )

        arr = np.array(pil_image)
        crop_y = (arr.shape[0] - self.resolution) // 2
        crop_x = (arr.shape[1] - self.resolution) // 2
        arr = arr[crop_y : crop_y + self.resolution, crop_x : crop_x + self.resolution]
        arr = arr.astype(np.float32) / 127.5 - 1

        out_dict = {}
        if self.local_classes is not None:
            out_dict["y"] = np.array(self.local_classes[idx], dtype=np.int64)

        arr = np.expand_dims(arr, axis=0)
        
        return arr, out_dict


class Cooccurrence1x2(Dataset):
    """Images (1 x 32 x 64 in [-1, 1]) and y = (d1, d2) for the rows of a split CSV such as <root>/splits/train_0.95.csv.
    Images keep their full 32 x 64 size and are read into memory once, as reading them from the network filesystem
    is slower than a training step."""

    def __init__(self, csv_path, class_cond=True, shard=0, num_shards=1):
        super().__init__()
        root = Path(csv_path).resolve().parent.parent
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))[shard:][::num_shards]
        self.paths = [root / r["path"] for r in rows]
        with ThreadPoolExecutor(16) as pool:
            self.pixels = np.stack(list(pool.map(lambda p: np.asarray(Image.open(p).convert("L")), self.paths)))
        self.labels = np.array([[int(r["d1"]), int(r["d2"])] for r in rows], dtype=np.int64)
        self.groups = self.labels[:, 0] * 10 + self.labels[:, 1]
        self.class_cond = class_cond

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        arr = self.pixels[idx].astype(np.float32) / 127.5 - 1
        return arr[None], ({"y": self.labels[idx]} if self.class_cond else {})
