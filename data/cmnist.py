from torchvision import transforms
import random
from PIL import Image
import os
from torch.utils.data import Dataset
import torch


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
    print ("Total images loaded = ", len(images))
    return images[:min(max_dataset_size, len(images))]


class CMNIST(Dataset):
    def __init__(self, path, pad = True, from_dataset_file=False, ip_transforms=None, customized_path_list=None):
        super().__init__()
        if ip_transforms:
            self.img_transform = ip_transforms
        else:
            transform_list = []
            if pad:
                transform_list.append(transforms.Pad(18))
            transform_list.append(transforms.ToTensor())
            transform_list.append(transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)))
            self.img_transform = transforms.Compose(transform_list)
        self.dir = path
        self.from_dataset_file = from_dataset_file

        if customized_path_list:
            self.all_paths = customized_path_list
        else:
            if isinstance(self.dir, list):
                for each_dir in self.dir:
                    self.all_paths.extend(make_dataset(each_dir))
            else:
                self.all_paths = make_dataset(self.dir)
            self.lbl1 = []
            self.lbl2 = []
            for path in self.all_paths:
                path_split = path.split("_")
                self.lbl1.append(int(path_split[-2]))
                self.lbl2.append(int(path_split[-1].replace(".png", "")))
            self.lbl1 = torch.FloatTensor(self.lbl1)
            self.lbl2 = torch.FloatTensor(self.lbl2)
        self.total_size = len(self.all_paths)
        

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
        A = self.img_transform(A_img)
        path_split = A_path.split("_")
        lbl1_ = int(path_split[-2])
        lbl2_ = int(path_split[-1].split(".")[0])

        if lbl1_ == lbl2_:
            grp1 = lbl1_
            grp2 = lbl2_
        else:
            grp1 = lbl1_ + 10
            grp2 = lbl2_ + 10
        
        if not self.from_dataset_file:
            return A, [lbl1_, lbl2_]
        else:
            return A, lbl1_, lbl2_, grp1, grp2

    def __len__(self):
        return self.total_size