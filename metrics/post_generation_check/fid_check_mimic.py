import os
import torch
import random
import numpy as np
from pytorch_fid import fid_score
import pandas as pd
from sklearn.model_selection import train_test_split
from data.mimic import mimic
from tqdm import tqdm
from pytorch_fid.inception import InceptionV3
from torch.utils.data import DataLoader
import argparse

def get_relevant_img_paths(path, for_data):
    lbl1_lbl2_groups = [[0,0],[0,1],[1,0],[1,1]]
    all_image_paths = []
    cs_1 = []
    cs_2 = []
    majority_limit = 2500
    minority_limit = 2500
    count_1 = 0
    count_2 = 0
    count_3 = 0
    count_4 = 0

    if for_data == "real":
        lbl1_samples = []
        lbl2_samples = []
        real_dataset = mimic ()["test"]
        real_dataloader = DataLoader(real_dataset, batch_size=128, shuffle = True, drop_last=False)
        for _, (_, img_paths, labels) in enumerate(tqdm(real_dataloader)):
            lbl1_labels = labels[0]
            lbl2_labels = labels[1]

            all_image_paths.extend(list(img_paths))
            lbl1_samples.extend(lbl1_labels.numpy())
            lbl2_samples.extend(lbl2_labels.numpy())
    else: #generated
        lbl1_samples = []
        lbl2_samples = []
        for root, _, fnames in sorted(os.walk(path, followlinks=True)):
            random.shuffle(fnames)
            for fname in fnames:
                if fname.endswith('.jpg') or fname.endswith('.png'):
                    path = os.path.join(root, fname)
                    splitted_gen_file= fname.split("_")
                    lbl2 = int(splitted_gen_file[-1].split(".")[0])
                    lbl1 = int(splitted_gen_file[-2])
                    all_image_paths.append(path)
                    lbl1_samples.append(lbl1)
                    lbl2_samples.append(lbl2)

    print(len(all_image_paths))

    for idx, fname in enumerate(all_image_paths):
        if fname.endswith('.jpg') or fname.endswith('.png'):
            path = fname #os.path.join(root, fname)
            splitted_gen_file= fname.split("_")
            lbl1 = lbl1_samples[idx]
            lbl2 = lbl2_samples[idx]
            
            if lbl1 == lbl1_lbl2_groups[0][0] and lbl2 == lbl1_lbl2_groups[0][1]:
                if (majority_limit is None) or (count_1 <=majority_limit-1):
                    count_1+=1
                    cs_1.append(path)
            elif lbl1 == lbl1_lbl2_groups[1][0] and lbl2 == lbl1_lbl2_groups[1][1]:
                if (minority_limit is None) or (count_2 <=minority_limit-1):
                    count_2+=1
                    cs_2.append(path)
            elif lbl1 == lbl1_lbl2_groups[2][0] and lbl2 == lbl1_lbl2_groups[2][1]:
                if (minority_limit is None) or (count_3 <=minority_limit-1):
                    count_3+=1
                    cs_2.append(path)
            elif lbl1 == lbl1_lbl2_groups[3][0] and lbl2 == lbl1_lbl2_groups[3][1]:
                if (majority_limit is None) or (count_4 <=majority_limit-1):
                    count_4+=1
                    cs_1.append(path)
    return cs_1, cs_2



def get_fids(paths, limit):
    bs = limit if limit < 50 else 50
    dims = 2048
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block_idx]).to(device)

    files_1 = sorted(paths[0])
    files_2 = sorted(paths[1])
    m1, s1 = fid_score.calculate_activation_statistics(files_1, model, bs,
                                            dims, device, 1)
    m2, s2 = fid_score.calculate_activation_statistics(files_2, model, bs,
                                            dims, device, 1)
    fid_score_minority = fid_score.calculate_frechet_distance(m1,s1,m2,s2)
    return fid_score_minority


def run_fid_gen_process(path_to_gen_data, real_img_paths, limit):
    print("Data path::::::::::::::")
    print(path_to_gen_data)
    
    gen_img_paths_maj, gen_img_paths_min = get_relevant_img_paths(path_to_gen_data, for_data='generated')

    if len(gen_img_paths_maj)>0:
        fid_val_maj = get_fids([real_img_paths[0], gen_img_paths_maj], limit)
        print(" - maj grp fid: ", fid_val_maj)
    if len(gen_img_paths_min)>0:
        fid_val_min = get_fids([real_img_paths[1], gen_img_paths_min], limit)
        print(" - min grp fid: ", fid_val_min)


def seed_everything(seed=55):
    random.seed(seed)
    os.environ['PYTHONASSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


parser = argparse.ArgumentParser()   
parser.add_argument('--gen_paths', '-dp', nargs='+', required=True)
args = parser.parse_args()

# Real Data
seed= 1225
seed_everything(seed)
device = torch.device('cuda' if (torch.cuda.is_available()) else 'cpu')
limit = 5000

real_img_paths_maj, real_img_paths_min = get_relevant_img_paths(None, for_data='real')

data_path = args.gen_paths

for path_to_gen_data in data_path:
    seed= 1225
    seed_everything(seed)
    run_fid_gen_process(path_to_gen_data, [real_img_paths_maj, real_img_paths_min], limit)
    print("=======================================")
