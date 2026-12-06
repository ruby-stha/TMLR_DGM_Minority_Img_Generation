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
    idx: int, df: pd.DataFrame, data_dir: str
) -> Tuple[Image.Image, torch.Tensor, MIMICMetadata]:
    """Get a single data point from the MIMIC-CXR dataframe.

    References:
    Written by Charles Jones.
    https://github.com/biomedia-mira/chexploration/blob/main/notebooks/mimic.sample.ipynb

    Args:
        idx (int): Index of the data point to retrieve.
        df (pd.DataFrame): Dataframe containing the MIMIC-CXR data.
        data_dir (str): Path to the directory containing the preprocessed data.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Tuple containing the image and binary label.
            label 0 represents no finding, 1 represents pleural effusion.
    """
    img_path = os.path.join(data_dir, df.iloc[idx]["path_preproc"])
    img = Image.open(img_path)
    if df.iloc[idx]["disease"] == "Pleural Effusion":
        label = torch.tensor(1)
    elif df.iloc[idx]["disease"] == "No Finding":
        label = torch.tensor(0)
    else:
        raise ValueError(
            f"Invalid label {df.iloc[idx]['disease']}.",
            "We expect either 'pleural_effusion' or 'no_finding'.",
        )

    age = df.iloc[idx]["age"]
    sex = df.iloc[idx]["sex_label"]
    race = df.iloc[idx]["race_label"]
    old = df.iloc[idx]['old']

    meta = MIMICMetadata(age=age, sex=sex, race=race, old=old)
    fname = img_path.split("/")[-1]
    return img, label, meta, fname


class MIMIC(Dataset):
    def __init__(
        self,
        split,
        bias_conflict_ratio,
        split_path,
        data_dir,
        cache=False,
        transform=None,
        parents_x=None,
        concat_pa=False,
        return_path = False
    ):
        super().__init__()
        self.split = split
        self.bias_conflict_ratio=bias_conflict_ratio
        self.split_path=split_path
        self.concat_pa = concat_pa
        self.parents_x = parents_x
        split_df = pd.read_csv(split_path)
        # remove rows whose disease label is neither No Finding nor Pleural Effusion
        self.split_df = split_df[
            (split_df["disease"] == "No Finding")
            | (split_df["disease"] == "Pleural Effusion")
        ].reset_index(drop=True)

        self.median_age = self.split_df["age"].median()
        
        self.split_df = self.split_df[ (self.split_df['age'] <= (self.median_age - 10)) | (self.split_df['age'] >= (self.median_age + 10))]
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

        if "train" in split_path:
            self.split_df = pd.concat([split_grp_0[:7030], split_grp_1[:7030], split_grp_2[:4801], split_grp_3[:4801]]).reset_index(drop=True)
            
            if self.bias_conflict_ratio != 1.0:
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
        print (self.group_counts)
        self.split_df = self.split_df.sample(frac=1, random_state=42)
        
        
        self.data_dir = data_dir
        self.img_dir = "/scratch/mimic-2.0/gcp/files/"
        self.cache = cache
        self.transform = transform
        self.return_path = return_path

        if self.cache:
            self.imgs = []
            self.labels = []
            self.meta = []
            self.fnames = []
            for idx, _ in tqdm(
                self.split_df.iterrows(), total=len(self.split_df), desc="Caching MIMIC"
            ):
                assert isinstance(idx, int)
                img, label, meta, fname = read_mimic_from_df(idx, self.split_df, self.img_dir)
                self.imgs.append(img)
                self.labels.append(label)
                self.meta.append(meta)
                self.fnames.append(fname)

    def __len__(self):
        return len(self.split_df)

    def __getitem__(self, idx: int) -> Dict[str, Tensor]:
        if self.cache:
            img = self.imgs[idx]
            label = self.labels[idx]
            meta = self.meta[idx]
            fnames = self.fnames[idx]
        else:
            img, label, meta, fname = read_mimic_from_df(idx, self.split_df, self.img_dir)
        img = self.transform(img)
        age = meta["age"]
        old = meta['old']

        if "train" in self.split_path:
            #v_age : age as structure, disease as texture
            if old == label: #aligned
                os.makedirs(f"/home/all_data/mimic_biaswap_256/v_age/{self.bias_conflict_ratio}/files/preproc_256x256/{self.split}/align/{old}/", exist_ok=True)
                img.save(f"/home/all_data/mimic_biaswap_256/v_age/{self.bias_conflict_ratio}/files/preproc_256x256/{self.split}/align/{old}/img_{idx}_{fname}_{label}_{old}.png")
            else: #conflicting
                os.makedirs(f"/home/all_data/mimic_biaswap_256/v_age/{self.bias_conflict_ratio}/files/preproc_256x256/{self.split}/conflict/{old}/", exist_ok=True)
                img.save(f"/home/all_data/mimic_biaswap_256/v_age/{self.bias_conflict_ratio}/files/preproc_256x256/{self.split}/conflict/{old}/img_{idx}_{fname}_{label}_{old}.png")

            #v_disease : disease as structure, age as texture
            # if old == label: #aligned
            #     os.makedirs(f"/home/all_data/mimic_biaswap_256/v_disease/{self.bias_conflict_ratio}/files/preproc_256x256/{self.split}/align/{label}/", exist_ok=True)
            #     img.save(f"/home/all_data/mimic_biaswap_256/v_disease/{self.bias_conflict_ratio}/files/preproc_256x256/{self.split}/align/{label}/img_{idx}_{fname}_{label}_{old}.png")
            # else: #conflicting
            #     os.makedirs(f"/home/all_data/mimic_biaswap_256/v_disease/{self.bias_conflict_ratio}/files/preproc_256x256/{self.split}/conflict/{label}/", exist_ok=True)
            #     img.save(f"/home/all_data/mimic_biaswap_256/v_disease/{self.bias_conflict_ratio}/files/preproc_256x256/{self.split}/conflict/{label}/img_{idx}_{fname}_{label}_{old}.png")
        else:
            os.makedirs(f"/home/all_data/mimic_biaswap_256/files/preproc_256x256/{self.split}", exist_ok=True)
            img.save(f"/home/all_data/mimic_biaswap_256/files/preproc_256x256/{self.split}/img_{idx}_{fname}_{label}_{old}.png")

        addn_transform=TF.Compose(
            [
                TF.PILToTensor()
            ]
        )
        img = addn_transform(img)


        
        main_group = label * 2 + old
        sup_group = old*2 + label
        if self.return_path:
            return "", img, label, old, main_group, sup_group
        return img, label, old, main_group, sup_group


def preprocess_mimic(sample: Dict[str, Tensor]) -> Dict[str, Tensor]:
    for k, v in sample.items():
        if k != "x":
            sample[k] = torch.tensor([v])
            if k == "race":
                sample[k] = F.one_hot(sample[k], num_classes=3).squeeze()
            elif k == "age":
                sample[k] = sample[k] / 100 * 2 - 1  # [-1,1]
    return sample


def mimic(bias_conflict_ratio:float = 1.0, augmentation: Optional[Dict[str, torchvision.transforms.Compose]] = None): 
    data_dir = "/scratch/mimic-2.0/gcp/chexploration/datafiles/mimic"
    if augmentation is None:
        augmentation = {}
        augmentation["train"] = TF.Compose(
            [
                TF.Pad(16)
            ]
        )
        augmentation["eval"] = augmentation["train"]

    datasets = {}
    for split in ["train", "val", "test"]:
        datasets[split] = MIMIC(
            split=split,
            bias_conflict_ratio = bias_conflict_ratio,
            data_dir= data_dir,
            split_path=os.path.join(data_dir, f"mimic.sample.{split}.csv"),
            cache=False,
            parents_x=["age", "finding"],
            concat_pa=False,
            transform=augmentation[("eval" if split != "train" else split)],
        )
    return datasets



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


class MIMIC_Test(Dataset):
    def __init__(self, path, transform = None, return_path = False, weighthing = False):
        super().__init__()
        self.dir = path
        self.all_paths = make_dataset(self.dir)
        self.total_size = len(self.all_paths)
        self.img_transform = transform
        self.return_path = return_path
        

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
        label = int(path_split[-2])
        old = int(path_split[-1].replace(".png", ""))

        main_group = label * 2 + old
        sup_group = old*2 + label
        if self.return_path:
            return "", img, label, old, main_group, sup_group, 1
        return img, label, old, main_group, sup_group, 1
    

    def __len__(self):
        return self.total_size
