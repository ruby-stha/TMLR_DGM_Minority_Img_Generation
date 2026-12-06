import os
import csv
import math
import h5py
import torch
import random
import numpy as np
import pandas as pd
import blobfile as bf

from os import path as osp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
# from mpi4py import MPI
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Dataset


# ============================================================================
# ImageFolder dataloader
# ============================================================================


def load_data(
    *,
    data_dir,
    batch_size,
    image_size,
    class_cond=False,
    deterministic=False,
    random_crop=False,
    random_flip=True,
):
    if not data_dir:
        raise ValueError("unspecified data directory")
    all_files = _list_image_files_recursively(data_dir)
    classes = None
    if class_cond:
        # Assume classes are the first part of the filename,
        # before an underscore.
        class_names = [bf.basename(path).split("_")[0] for path in all_files]
        sorted_classes = {x: i for i, x in enumerate(sorted(set(class_names)))}
        classes = [sorted_classes[x] for x in class_names]
    dataset = ImageDataset(
        image_size,
        all_files,
        classes=classes,
        shard=MPI.COMM_WORLD.Get_rank(),
        num_shards=MPI.COMM_WORLD.Get_size(),
        random_crop=random_crop,
        random_flip=random_flip,
    )
    if deterministic:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=1, drop_last=True
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=1, drop_last=True
        )
    while True:
        yield from loader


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
    def __init__(
        self,
        resolution,
        image_paths,
        classes=None,
        shard=0,
        num_shards=1,
        random_crop=False,
        random_flip=True,
    ):
        super().__init__()
        self.resolution = resolution
        self.local_images = image_paths[shard:][::num_shards]
        self.local_classes = None if classes is None else classes[shard:][::num_shards]
        self.random_crop = random_crop
        self.random_flip = random_flip

    def __len__(self):
        return len(self.local_images)

    def __getitem__(self, idx):
        path = self.local_images[idx]
        with bf.BlobFile(path, "rb") as f:
            pil_image = Image.open(f)
            pil_image.load()
        pil_image = pil_image.convert("RGB")

        if self.random_crop:
            arr = random_crop_arr(pil_image, self.resolution)
        else:
            arr = center_crop_arr(pil_image, self.resolution)

        if self.random_flip and random.random() < 0.5:
            arr = arr[:, ::-1]

        arr = arr.astype(np.float32) / 127.5 - 1

        out_dict = {}
        if self.local_classes is not None:
            out_dict["y"] = np.array(self.local_classes[idx], dtype=np.int64)
        return np.transpose(arr, [2, 0, 1]), out_dict


def center_crop_arr(pil_image, image_size):
    # We are not on a new enough PIL to support the `reducing_gap`
    # argument, which uses BOX downsampling at powers of two first.
    # Thus, we do it by hand to improve downsample quality.
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size]


def random_crop_arr(pil_image, image_size, min_crop_frac=0.8, max_crop_frac=1.0):
    min_smaller_dim_size = math.ceil(image_size / max_crop_frac)
    max_smaller_dim_size = math.ceil(image_size / min_crop_frac)
    smaller_dim_size = random.randrange(min_smaller_dim_size, max_smaller_dim_size + 1)

    # We are not on a new enough PIL to support the `reducing_gap`
    # argument, which uses BOX downsampling at powers of two first.
    # Thus, we do it by hand to improve downsample quality.
    while min(*pil_image.size) >= 2 * smaller_dim_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = smaller_dim_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = random.randrange(arr.shape[0] - image_size + 1)
    crop_x = random.randrange(arr.shape[1] - image_size + 1)
    return arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size]


# ============================================================================
# CMNIST and MIMIC dataloader
# ============================================================================


def load_data_addn(
    *,
    data_dir, #e.g.: /shared/datasets/cmnist/0.5pct
    batch_size,
    dataset_name,
    partition='train',
    class_cond=False,
    query_label = -1,
    deterministic=False,
    image_size=64,
):
    if dataset_name == "cmnist":
        dataset = CMNIST(data_dir, partition, class_cond, query_label)
    elif dataset_name == "mimic":
        dataset = MIMIC(data_dir, partition, class_cond, query_label)
    elif dataset_name in CELEBA_DATASETS:
        dataset = CelebA(data_dir, dataset_name, image_size, partition, class_cond)
    elif dataset_name == "cooccurrence_1x2":
        dataset = Cooccurrence1x2(data_dir, class_cond, query_label)
    else:
        raise ValueError(f"Unknown dataset_name {dataset_name!r}")

    if deterministic:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=False, num_workers=5, drop_last=True
        )
    else:
        loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True, num_workers=5, drop_last=True
        )
    while True:
        yield from loader



IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
    '.tif', '.TIF', '.tiff', '.TIFF', '.webp',
]


def is_image_file(filename):
    return any(filename.endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir, max_dataset_size=float("inf")):
    images = []
    assert os.path.isdir(dir), '%s is not a valid directory' % dir
    for root, _, fnames in sorted(os.walk(dir, followlinks=True)):
        for fname in fnames:
            if is_image_file(fname):
                path = os.path.join(root, fname)
                images.append(path)
    random.shuffle(images)
    return images[:min(max_dataset_size, len(images))]


# ============================================================================
# CMNIST Dataset
# ============================================================================

class CMNIST(Dataset):
    def __init__(self, 
                data_dir,
                partition,
                class_cond=False,
                query_label=-1,
                customized_path_list=[]):
        super().__init__()
        transform_list = []
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
        if len(customized_path_list) == 0:
            if partition == 'train':
                path = os.path.join(data_dir, "train_dataset") if 'Balanced' in data_dir else os.path.join(data_dir, "train")
            elif partition == 'val':
                path = os.path.join(data_dir, "valid_dataset") if 'Balanced' in data_dir else os.path.join(data_dir, "valid")
            elif partition == 'test':
                path = "/shared/datasets/cmnist/test"
            else:
                raise ValueError(f'Unkown partition {partition}')
            self.dir = path
            self.all_paths = make_dataset(self.dir)
        else:
            self.all_paths = customized_path_list
        self.total_size = len(self.all_paths)
        self.img_transform = transforms.Compose(transform_list)
        self.class_cond = class_cond
        self.query = query_label
        

    def __getitem__(self, index):
        A_path = self.all_paths[index]
        return self.getitem_by_path(A_path)

    def getitem_by_path(self, A_path):
        try:
            A_img = Image.open(A_path).convert('RGB')
        except OSError as err:
            print(err)
            return self.__getitem__(random.randint(0, len(self) - 1))

        # apply image transformation
        img = self.img_transform(A_img)
        path_split = A_path.split("_")
        lbl_lbl1 = int(path_split[-2]) #digit
        lbl_lbl2 = int(path_split[-1].split(".")[0]) #color
        labels = np.array([lbl_lbl1, lbl_lbl2])

        if self.query != -1:
            return img, int(labels[int(self.query)])

        if self.class_cond:
            return img, {'y': labels}
        else:
            return img, {}

    def __len__(self):
        return self.total_size

# ============================================================================
# MIMIC Dataset
# The /data/MIMIC was run with TF.Resize((64, 64)) and images were saved in a folder following 
# the format similar to Colored-MNIST: img_<idx>_<disease_lbl>_<agegroup_lbl>.png
# ============================================================================

class MIMIC(Dataset):
    def __init__(self, 
                data_dir,
                partition,
                class_cond=False,
                query_label=-1,
                customized_path_list=[]):
        super().__init__()
        transform_list = []
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize((0.5,), (0.5,)))
        if len(customized_path_list) == 0:
            if partition == 'train':
                path = os.path.join(data_dir, "train")
            elif partition in ['val', 'test']:
                path = os.path.join(os.path.dirname(data_dir), partition)
            else:
                raise ValueError(f'Unkown partition {partition}')
            self.dir = path
            self.all_paths = make_dataset(self.dir)
        else:
            self.all_paths = customized_path_list
        self.total_size = len(self.all_paths)
        self.img_transform = transforms.Compose(transform_list)
        self.class_cond = class_cond
        self.query = query_label
        

    def __getitem__(self, index):
        A_path = self.all_paths[index]
        return self.getitem_by_path(A_path)

    def getitem_by_path(self, A_path):
        try:
            A_img = Image.open(A_path)
        except OSError as err:
            print(err)
            return self.__getitem__(random.randint(0, len(self) - 1))

        # apply image transformation
        img = self.img_transform(A_img)
        path_split = A_path.split("_")
        lbl_lbl1 = int(path_split[-2]) #disease
        lbl_lbl2 = int(path_split[-1].split(".")[0]) #age-group
        labels = np.array([lbl_lbl1, lbl_lbl2])

        if self.query != -1:
            return img, int(labels[int(self.query)])

        if self.class_cond:
            return img, {'y': labels}
        else:
            return img, {}

    def __len__(self):
        return self.total_size


# ============================================================================
# CelebA dataloader
# ============================================================================

CELEBA_DATASETS = ("celeba", "celeba_reduced_1", "celeba_reduced_2")


class CelebA(Dataset):
    """CelebA restricted to blond or black hair, labelled y = [Hair_Color, Female].

    Hair_Color is 1 for blond and 0 for black. Male is inverted to Female so that the majority
    subgroups are (0, 0) and (1, 1) and the minority ones (0, 1) and (1, 0), as in CMNIST and MIMIC.
    In the training split, celeba_reduced_1 cuts the female-black subgroup to the size of the male-blond one
    and celeba_reduced_2 cuts both minority subgroups to 650 images.
    """

    def __init__(
        self,
        data_dir: str,
        dataset_name: str,
        image_size: int,
        partition: str = "train",
        class_cond: bool = False,
    ):
        super().__init__()
        if dataset_name not in CELEBA_DATASETS:
            raise ValueError(f"Unknown CelebA variant {dataset_name!r}")
        self.img_dir = osp.join(data_dir, "img_align_celeba")
        self.resolution = image_size
        self.class_cond = class_cond

        df_partition = pd.read_csv(osp.join(self.img_dir, "list_eval_partition.csv"))
        df = pd.read_csv(osp.join(self.img_dir, "list_attr_celeba.csv"))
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
            df = df.reset_index(drop=True)
            group = df["Female"] * 2 + df["Hair_Color"]

        self.x = df["File_name"].tolist()
        self.all_attr = df[["Hair_Color", "Female"]].to_numpy(dtype=np.int64)
        print(f"CelebA {dataset_name} ({partition}): {len(self.x)} images, "
              f"subgroup counts (Female * 2 + Hair_Color) = {group.value_counts().sort_index().tolist()}")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        with bf.BlobFile(osp.join(self.img_dir, self.x[idx]), "rb") as f:
            pil_image = Image.open(f)
            pil_image.load()
        arr = center_crop_arr(pil_image.convert("RGB"), self.resolution)
        arr = arr.astype(np.float32) / 127.5 - 1
        out_dict = {"y": self.all_attr[idx]} if self.class_cond else {}
        return np.transpose(arr, [2, 0, 1]), out_dict


class GeneratedCelebA(Dataset):
    def __init__(self, csv_path: str, image_size: int):
        super().__init__()
        df = pd.read_csv(csv_path)
        self.resolution = image_size
        self.x = df["path"].tolist()
        self.all_attr = df[["hair", "female"]].to_numpy(dtype=np.int64)
        group = df["female"] * 2 + df["hair"]
        print(f"Generated CelebA {csv_path}: {len(self.x)} images, "
              f"subgroup counts (Female * 2 + Hair_Color) = {group.value_counts().reindex(range(4), fill_value=0).tolist()}")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        with Image.open(self.x[idx]) as pil_image:
            arr = np.array(pil_image.convert("RGB"))
        if arr.shape[:2] != (self.resolution, self.resolution):
            raise ValueError(f"{self.x[idx]} is {arr.shape[1]}x{arr.shape[0]}, expected {self.resolution}")
        arr = arr.astype(np.float32) / 127.5 - 1
        return np.transpose(arr, [2, 0, 1]), {"y": self.all_attr[idx]}


# ============================================================================
# Co-occurrence MNIST (1x2) dataloader
# ============================================================================


class Cooccurrence1x2(Dataset):
    def __init__(self, csv_path, class_cond=False, query_label=-1):
        super().__init__()
        root = Path(csv_path).resolve().parent.parent
        with open(csv_path, newline="") as f:
            rows = list(csv.DictReader(f))
        self.paths = [root / r["path"] for r in rows]
        with ThreadPoolExecutor(16) as pool:
            self.pixels = np.stack(list(pool.map(lambda p: np.asarray(Image.open(p).convert("L")), self.paths)))
        self.labels = np.array([[int(r["d1"]), int(r["d2"])] for r in rows], dtype=np.int64)
        self.class_cond = class_cond
        self.query = query_label
        print(f"Loaded {len(rows)} images from {csv_path}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        arr = self.pixels[idx].astype(np.float32)[None] / 127.5 - 1
        if self.query != -1:
            return arr, int(self.labels[idx][int(self.query)])
        return arr, ({"y": self.labels[idx]} if self.class_cond else {})
