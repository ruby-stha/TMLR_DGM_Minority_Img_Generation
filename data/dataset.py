import numpy as np
from data.cmnist import CMNIST
from data.cooccurrence_1x2 import Cooccurrence1x2
from data.mimic import MIMIC
from torch.utils.data import DataLoader
from typing import List, Optional, Union
from torchvision import transforms as T
import torch
import os
from torch.utils.data.sampler import WeightedRandomSampler


class MainDataset():
    def __init__(
        self,
        dataset_name: str,
        train_data_path: str,
        val_data_path: str,
        test_data_path: str,
        n_classes: int = 10,
        train_batch_size: int = 10,
        val_batch_size: int = 10,
        test_batch_size: int = 1,
        resize: int = None,
        use_weighting = False,
        bias_conflict_ratio = None,
        gen_data_path = None,
        pad = False,
        data_root: Optional[str] = None,
        preload: bool = False,
        num_workers: int = 2,
        **kwargs,
    ):
        self.dataset_name = dataset_name
        self.train_data_path = train_data_path
        self.val_data_path = val_data_path
        self.test_data_path = test_data_path
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.test_batch_size = test_batch_size
        self.resize = resize
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.use_weighting = use_weighting
        self.bias_conflict_ratio = bias_conflict_ratio
        self.gen_data_path = gen_data_path
        self.pad = pad
        self.n_classes = n_classes
        self.data_root = data_root
        self.preload = preload
        self.num_workers = num_workers

    def setup(self) -> None:
        if self.dataset_name=="cmnist":
            self.train_dataset = CMNIST(self.train_data_path, self.pad, from_dataset_file=True)
            self.val_dataset = CMNIST(self.val_data_path, self.pad, from_dataset_file=True)
            self.test_dataset = CMNIST(self.test_data_path, self.pad, from_dataset_file=True)
        elif self.dataset_name == "cooccurrence_1x2":
            self.train_dataset = Cooccurrence1x2(self.train_data_path, self.data_root, preload=self.preload)
            self.val_dataset = Cooccurrence1x2(self.val_data_path, self.data_root, preload=self.preload)
            self.test_dataset = Cooccurrence1x2(self.test_data_path, self.data_root, preload=self.preload)
        elif self.dataset_name == "mimic":
            transforms = {"mimic" : {
                "train": T.Compose([
                    T.Resize((self.resize, self.resize)),
                    T.ToTensor(), 
                    T.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
                ]),
                "val": T.Compose([
                    T.Resize((self.resize, self.resize)),
                    T.ToTensor(), 
                    T.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
                ]),
                "test": T.Compose([
                    T.Resize((self.resize, self.resize)),
                    T.ToTensor(),
                    T.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
                ])
            }}
            splits = ["train", "val", "test"]
            if isinstance(self.train_data_path, list):
                self.train_split_path = [os.path.join(self.train_data_path[0], f"mimic.sample.{splits[0]}.csv"), self.train_data_path[1]]
                self.train_data_path = self.train_data_path[0]
            else:
                self.train_split_path = [os.path.join(self.train_data_path, f"mimic.sample.{splits[0]}.csv")]
            
            self.val_split_path = [os.path.join(self.val_data_path, f"mimic.sample.{splits[1]}.csv")]
            self.test_split_path = [os.path.join(self.test_data_path, f"mimic.sample.{splits[2]}.csv")]
            self.train_dataset = MIMIC (data_dir = self.train_data_path, bias_conflict_ratio= self.bias_conflict_ratio, split_paths = self.train_split_path, parents_x=["age", "finding"], transform=transforms["mimic"]["train"], from_dataset_file=True)
            self.val_dataset = MIMIC (data_dir = self.val_data_path, bias_conflict_ratio= self.bias_conflict_ratio, split_paths = self.val_split_path, parents_x=["age", "finding"], transform=transforms["mimic"]["val"], from_dataset_file=True)
            self.test_dataset = MIMIC (data_dir = self.test_data_path, bias_conflict_ratio= self.bias_conflict_ratio, split_paths = self.test_split_path, parents_x=["age", "finding"], transform=transforms["mimic"]["test"], from_dataset_file=True)
            
                
    # shuffle has been set as False to guarantee reproducibility of results in the following dataloaders.
    def train_dataloader(self) -> DataLoader:
        
        if self.use_weighting:
            if self.dataset_name == "cooccurrence_1x2":
                group_arr = self.train_dataset.groups
                group_counts = torch.bincount(group_arr).float()
            else:
                group_arr = (self.train_dataset.lbl1 * self.n_classes + self.train_dataset.lbl2).to(torch.int64)
                group_counts = torch.bincount(group_arr, minlength=self.n_classes ** 2).float()
            group_weights = torch.zeros_like(group_counts)
            nonzero = group_counts > 0
            group_weights[nonzero] = 1.0 / group_counts[nonzero]
            sample_weights = group_weights[group_arr]

            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True,
            )
            shuffle = False

            return DataLoader(
                self.train_dataset,
                batch_size=self.train_batch_size,
                shuffle=shuffle,
                sampler=sampler,
                num_workers=self.num_workers
            )

        return DataLoader(
            self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )

    def val_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return DataLoader(
            self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )
    
    def test_dataloader(self) -> Union[DataLoader, List[DataLoader]]:
        return DataLoader(
            self.test_dataset,
            batch_size=self.test_batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )
