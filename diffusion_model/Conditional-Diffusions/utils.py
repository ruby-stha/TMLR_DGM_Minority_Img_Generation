import blobfile as bf
import random

from image_datasets import celeba_split

def get_subgroups(num_classes=10):

    minority_map, majority_map = {}, {}

    for i in range(num_classes):
        for j in range(num_classes):
            if i == j:
                majority_map[(i,j)] = []
            else:
                minority_map[(i,j)] = []

    return majority_map, minority_map


def generate_subgroup_cond():

    res = {i: [] for i in range(10)}

    for i in range(10):
        for digit in range(10):
            for color in range(10):

                if ((color == i and digit != i) or 
                    (digit == i and color != i)):
                    res[i].append([color, digit])
      
    return res


def get_subgroup_files(subgroups, data_dir):

    for entry in sorted(bf.listdir(data_dir)):

        full_path = bf.join(data_dir, entry)
        ext = entry.split(".")[-1]

        if "." in entry and ext.lower() in ["jpg", "jpeg", "png", "gif"]:
            
            color, digit = entry.split('.')[0].split('_')[-1], entry.split('.')[0].split('_')[-2]

            key = (int(digit), int(color))
            
            if key in subgroups.keys():
                subgroups[key].append(full_path)

        elif bf.isdir(full_path):
            get_subgroup_files(subgroups, full_path)

    return subgroups


def get_parent_samples(maj_groups, min_groups, sample_count, color_cf=True):

    for (digit, color) in min_groups:

        for i in range(sample_count):

            parent = random.choice(maj_groups[(color, color)]) if color_cf else random.choice(maj_groups[(digit, digit)])
            
            min_groups[(digit, color)].append(parent)


def get_parent_samples_maj(maj_groups, min_groups, sample_count, num_classes=10, color_cf=True):

    for (digit, color) in maj_groups:

        parents = []

        for i in range(0, num_classes):

            if i == digit:
                continue

            if color_cf:
                parents.append((i, color)) 
            else:
                parents.append((digit, i))
        
        while (len(maj_groups[(digit, color)])) < sample_count:

            for parent in parents:

                if len(min_groups[parent]) == 0:
                    continue

                maj_groups[(digit, color)].append(random.choice(min_groups[parent]))


def get_celeba_subgroup_files(subgroups, data_dir, dataset_name, split="train"):
    # keys are (gender, hair), the (digit, color) of CMNIST; y = [hair, gender] is the condition the model was trained with
    paths, labels = celeba_split(data_dir, dataset_name, split)
    for path, (hair, gender) in zip(paths, labels.tolist()):
        if (gender, hair) in subgroups:
            subgroups[(gender, hair)].append((path, [hair, gender]))
    return subgroups
