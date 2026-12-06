import os
import shutil
import tempfile
import torch
from pytorch_fid import fid_score
import pandas as pd
from sklearn.model_selection import train_test_split
import argparse

def fill_temp_folder_by_data(path, CS_maj, CS_min, limit=None):
    lbl1_lbl2_groups = [[0,0],[1,1]]
    count_maj = 0
    count_min = 0
    
    majority_limit = 2500
    minority_limit = 22500

    all_images = []
    all_lbl1_labels = []
    all_lbl2_labels = []
    for root, _, fnames in sorted(os.walk(path, followlinks=True)):
        for fname in fnames:
            if fname.endswith('.jpg') or fname.endswith('.png'):
                splitted_gen_file= fname.split("_")
                lbl1 = int(splitted_gen_file[-2]) # be careful with this in case of non-binary
                lbl2 = int(splitted_gen_file[-1].split(".")[0])
                
                all_images.append(os.path.join(root, fname))
                all_lbl1_labels.append(lbl1)
                all_lbl2_labels.append(lbl2)
    
    if len(all_images) > limit: #25000
        df = pd.DataFrame({'images': all_images, 
                                'lbl1_labels': all_lbl1_labels, 
                                'lbl2_labels': all_lbl2_labels})
            
        all_images, _, lbl1_samples, _, lbl2_samples, _ = \
                train_test_split(df['images'], 
                                df['lbl1_labels'], df['lbl2_labels'],
                                train_size=limit, stratify=df[['lbl1_labels', 'lbl2_labels']], random_state=42)
    
    for fname in all_images:
        if fname.endswith('.jpg') or fname.endswith('.png'):
            path = fname
            splitted_gen_file= fname.split("_")
            lbl1 = int(splitted_gen_file[-2])
            lbl2 = int(splitted_gen_file[-1].split(".")[0])
            if lbl1 == lbl2:
                lbl1 = lbl2 = 0 #majority case
            else:
                lbl1 = lbl2 = 1 # minority case
            if lbl1 == lbl1_lbl2_groups[0][0] and lbl2 == lbl1_lbl2_groups[0][1]:
                if (majority_limit is None) or (count_maj <=majority_limit-1):
                    count_maj+=1
                    shutil.copy(path, CS_maj)
            elif lbl1 == lbl1_lbl2_groups[1][0] and lbl2 == lbl1_lbl2_groups[1][1]:
                if (minority_limit is None) or (count_min <=minority_limit-1):
                    count_min+=1
                    shutil.copy(path, CS_min)
    return count_maj, count_min

def get_fids(path, device, limit):
    bs = limit if limit < 50 else 50
    fid_val = fid_score.calculate_fid_given_paths(path,
                    bs,device,2048,1)
    return fid_val

def run_fid_gen_process(path_to_gen_data, real_temp_dir_maj_grp, real_temp_dir_min_grp, device, limit):
    print("Data path:")
    print(path_to_gen_data)
    gen_temp_dir_maj_grp = tempfile.mkdtemp()
    gen_temp_dir_min_grp = tempfile.mkdtemp()
    
    count_maj, count_min = fill_temp_folder_by_data(path_to_gen_data, gen_temp_dir_maj_grp, gen_temp_dir_min_grp, limit=limit)

    print("Majority gen data count: ", count_maj)
    print("Minority gen data count: ", count_min)

    if count_maj > 0:
        fid_val_maj = get_fids([real_temp_dir_maj_grp, gen_temp_dir_maj_grp], device, limit)
        print(" - maj: ", fid_val_maj)
    if count_min > 0:
        fid_val_min = get_fids([real_temp_dir_min_grp, gen_temp_dir_min_grp], device, limit)
        print(" - min: ", fid_val_min)
    
    shutil.rmtree(gen_temp_dir_maj_grp)
    shutil.rmtree(gen_temp_dir_min_grp)
    return fid_val_maj, fid_val_min


parser = argparse.ArgumentParser()   
parser.add_argument('--gen_paths', '-dp', nargs='+', required=True)
args = parser.parse_args()
# Real Data
device = torch.device('cuda' if (torch.cuda.is_available()) else 'cpu')
limit = 25000
real_temp_dir_maj_grp = tempfile.mkdtemp()
real_temp_dir_min_grp = tempfile.mkdtemp()

by_data = True
if by_data:
    path_to_real = "/home/all_data/cmnist/ColoredMNIST-BalancedCls/metric_calc"
    fill_temp_folder_by_data(path_to_real, real_temp_dir_maj_grp, real_temp_dir_min_grp, limit=limit)

print("Path To Real: ", path_to_real)
print("Analyzing using "+ str(limit)+ " data")
print("==================================================================")

for path_to_gen_data in args.gen_paths:
    run_fid_gen_process(path_to_gen_data, real_temp_dir_maj_grp, real_temp_dir_min_grp, device, limit)

shutil.rmtree(real_temp_dir_maj_grp)
shutil.rmtree(real_temp_dir_min_grp)