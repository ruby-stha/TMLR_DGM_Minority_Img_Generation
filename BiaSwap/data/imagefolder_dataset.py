import random
from data.base_dataset import BaseDataset, get_transform
from data.image_folder import make_dataset
from PIL import Image
import os


class ImageFolderDataset(BaseDataset):
    def __init__(self, opt):
        BaseDataset.__init__(self, opt)
        self.dir_A = opt.dataroot

        self.A_paths = sorted(make_dataset(self.dir_A))
        self.A_size = len(self.A_paths)
        self.transform_A = get_transform(self.opt, grayscale=True)

    def __getitem__(self, index):
        A_path = self.A_paths[index % self.A_size]
        return self.getitem_by_path(A_path)

    def getitem_by_path(self, A_path):
        try:
            A_img = Image.open(A_path)
            #Conflict file retrieval
            main_path_conflict = os.path.dirname(A_path).replace("align","conflict")
            files = os.listdir(main_path_conflict)
            random_f=random.choice(files)
            final_conflict_path = main_path_conflict+f"/{random_f}"
            C_img = Image.open(final_conflict_path)

        except OSError as err:
            print(err)
            return self.__getitem__(random.randint(0, len(self) - 1))

        # apply image transformation
        A = self.transform_A(A_img)
        C = self.transform_A(C_img)

        return {'real_A': A, 'path_A': A_path, 'conflict_C': C}

    def __len__(self):
        return self.A_size
