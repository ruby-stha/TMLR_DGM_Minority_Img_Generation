import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as TF
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
import os
from typing import Dict, List, Optional, Tuple, TypedDict
from tqdm import tqdm
import random

class MIMICMetadata(TypedDict):
    age: float  # age in years
    sex: int  # 0 -> male , 1 -> female
    race: int  # 0 -> white , 1 -> asian , 2 -> black
    old: int # 0 -> young, 1 -> old


def read_mimic_from_df(
    idx: int, df: pd.DataFrame, data_dir: str, from_dataset_file: bool,
) -> Tuple[Image.Image, torch.Tensor, MIMICMetadata]:
    """Get a single data point from the MIMIC-CXR dataframe.

    References:
    Adapted from Charles Jones.
    https://github.com/biomedia-mira/chexploration/blob/main/notebooks/mimic.sample.ipynb

    """
    img_path = os.path.join(data_dir, df.iloc[idx]["path_preproc"])
    if from_dataset_file:
        img = Image.open(img_path).convert("RGB")
    else:
        img = Image.open(img_path)
    if df.iloc[idx]["disease"] == "Pleural Effusion":
        label = torch.tensor(1)
    elif df.iloc[idx]["disease"] == "No Finding":
        label = torch.tensor(0)
    else:
        label = torch.tensor(df.iloc[idx]["disease"])

    age = df.iloc[idx]["age"]
    sex = df.iloc[idx]["sex_label"]
    race = df.iloc[idx]["race_label"]
    old = df.iloc[idx]['old']

    meta = MIMICMetadata(age=age, sex=sex, race=race, old=old)
    return img, label, meta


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


class MIMIC(Dataset):
    def __init__(
        self,
        split_paths,
        data_dir,
        transform=None,
        parents_x=None,
        bias_conflict_ratio = 0.05,
        from_dataset_file = False
    ):
        super().__init__()
        self.from_dataset_file = from_dataset_file
        self.parents_x = parents_x
        self.bias_conflict_ratio = bias_conflict_ratio
        split_path = split_paths[0]
        split_df = pd.read_csv(split_path)
        # remove rows whose disease label is neither No Finding nor Pleural Effusion
        self.split_df = split_df[
            (split_df["disease"] == "No Finding")
            | (split_df["disease"] == "Pleural Effusion")
        ].reset_index(drop=True)
        
        # age [min,median,max] [16,65,99]
        self.median_age = self.split_df["age"].median()
        self.split_df = self.split_df[ (self.split_df['age'] <= (self.median_age - 10)) | (self.split_df['age'] >= (self.median_age + 10))] #We observed better accuracy for oracle without considering the boundary age cases
        self.split_df["old"] = self.split_df["age"] > self.median_age
        self.split_df["old"] = self.split_df["old"].astype('int')
        
        self.group_arr = self.split_df.apply(lambda row: (0 if row["disease"] == "No Finding" else 1) * 2 + row["old"], axis=1)
        self.group_counts = torch.tensor(self.group_arr.value_counts().sort_index().tolist())
        
        self.split_df["group_arr"] = self.group_arr

        split_grp_0 = self.split_df[self.split_df["group_arr"]==0]
        split_grp_1 = self.split_df[self.split_df["group_arr"]==1]
        split_grp_2 = self.split_df[self.split_df["group_arr"]==2]
        split_grp_3 = self.split_df[self.split_df["group_arr"]==3]

        split_grp_0 = split_grp_0.sample(frac=1, random_state=55)
        split_grp_1 = split_grp_1.sample(frac=1, random_state=55)
        split_grp_2 = split_grp_2.sample(frac=1, random_state=55)
        split_grp_3 = split_grp_3.sample(frac=1, random_state=55)

        self.split_df = pd.concat([split_grp_0[:7030], split_grp_1[:7030], split_grp_2[:4801], split_grp_3[:4801]]).reset_index(drop=True)
        
        if self.bias_conflict_ratio != 1:
            majority_subgroup_sample_count = sum(((self.split_df["old"] == 1) & (self.split_df["disease"] == "Pleural Effusion")) | ((self.split_df["old"] == False) & (self.split_df["disease"] == "No Finding")))
            
            samples_per_conflict_subgroup = int((self.bias_conflict_ratio/(1-self.bias_conflict_ratio)) * majority_subgroup_sample_count)//2
            self.split_df = self.split_df.sample(frac=1, random_state=42)
            
            min_subgroup1_mask = ((self.split_df["old"] == False) & (self.split_df["disease"] == "Pleural Effusion"))
            min_subgroup2_mask = ((self.split_df["old"] == True) & (self.split_df["disease"] == "No Finding"))
            
            min_subgroup1_df = self.split_df[min_subgroup1_mask].reset_index(drop=True)
            min_subgroup2_df = self.split_df[min_subgroup2_mask].reset_index(drop=True)
            
            self.split_df = self.split_df[(~min_subgroup1_mask & ~min_subgroup2_mask)].reset_index(drop=True)
            
            self.split_df = pd.concat([self.split_df, min_subgroup1_df.iloc[:samples_per_conflict_subgroup], min_subgroup2_df.iloc[:samples_per_conflict_subgroup]]).reset_index(drop=True)
        
        self.group_arr = self.split_df.apply(lambda row: (0 if row["disease"] == "No Finding" else 1) * 2 + row["old"], axis=1)
        self.group_counts = torch.tensor(self.group_arr.value_counts().sort_index().tolist())

        print("Group counts: ", self.group_counts)
        self.split_df = self.split_df.sample(frac=1, random_state=42)
        self.split_df['generated'] = 0

        if len(split_paths) > 1:
            i = 1
            while i < len(split_paths):
                curr_path = split_paths[i]
                paths = make_dataset(curr_path)
                generated = [1 for _ in range (len(paths))]
                new_data = []
                
                for j, path in enumerate (paths):
                    path_split = path.split("_")
                    lbl1 = int(path_split[-2]) 
                    lbl2 = int(path_split[-1].replace(".png", "")) 
                    new_data.append((paths[j], lbl1, lbl2, generated[j]))
                
                new_df = pd.DataFrame(new_data, columns=[ "path_preproc", "disease", "old", "generated"])
                self.split_df = pd.concat([self.split_df, new_df], ignore_index=True)
                i += 1
        
        self.data_dir = data_dir
        self.img_dir = "/scratch/mimic-2.0/gcp/files/"
        self.transform = transform

        self.imgs = []
        self.lbl1 = []
        self.lbl2 = []
        for idx, _ in tqdm(
            self.split_df.iterrows(), total=len(self.split_df), desc="Caching MIMIC"
        ):
            assert isinstance(idx, int)
            img, label, meta = read_mimic_from_df(idx, self.split_df, self.img_dir, self.from_dataset_file)
            img = self.transform (img)
            self.imgs.append(img)
            self.lbl1.append(label)
            self.lbl2.append(meta['old'])
            
        self.lbl1 = torch.tensor(self.lbl1, dtype=torch.int)
        self.lbl2 = torch.tensor(self.lbl2, dtype=torch.int)


    def __len__(self):
        return len(self.split_df)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        img = self.imgs[idx]
        lbl1 = self.lbl1[idx]   #presence / absence of disease
        lbl2 = self.lbl2[idx]   #young / old

        grp1 = lbl1 * 2 + lbl2
        grp2 = lbl2 * 2 + lbl1

        if not self.from_dataset_file:
            return img, [lbl1, lbl2]
        else:
            return img, lbl1, lbl2, grp1, grp2


def mimic(augmentation: Optional[Dict[str, torchvision.transforms.Compose]] = None): 
    data_dir = "/scratch/mimic-2.0/gcp/chexploration/datafiles/mimic"
    if augmentation is None:
        augmentation = {}
        augmentation["train"] = TF.Compose(
            [
                TF.Resize((64, 64), antialias=None),
                TF.PILToTensor(),
            ]
        )
        augmentation["eval"] = augmentation["train"]

    datasets = {}
    for split in ["train", "val", "test"]:
        datasets[split] = MIMIC(
            data_dir= data_dir,
            split_path=os.path.join(data_dir, f"mimic.sample.{split}.csv"),
            parents_x=["age", "finding"],
            transform=augmentation[("eval" if split != "train" else split)],
        )
    return datasets


class MIMIC_Generated(Dataset):
    def __init__(
        self,
        path,
        transform,
        from_cls_check=False,
        unconditional=False
    ):
        self.all_paths = make_dataset(path)
        self.transform = transform
        self.from_cls_check = from_cls_check
        self.unconditional = unconditional
    
    def __len__(self):
        return len(self.all_paths)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        img_path = self.all_paths[idx]
        if self.from_cls_check == True:
            img = Image.open(img_path).convert('RGB')
        else:
            img = Image.open(img_path)
        
        img = self.transform(img)
        
        if self.unconditional:
            return img, img_path
        else:
            path_split = img_path[:-4].split("_")
            lbl1 = int(path_split[-2])
            lbl2 = int(path_split[-1])
            return img, [lbl1, lbl2]