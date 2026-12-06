import os
import yaml
import math
import random
import argparse
import itertools
import numpy as np
import os.path as osp
import matplotlib.pyplot as plt

from PIL import Image
from time import time
from os import path as osp
from multiprocessing import Pool

import torch
from torch.utils import data

import copy

from torchvision import transforms
from torchvision import datasets

from core import dist_util
from core.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    create_classifier,
    args_to_dict,
    add_dict_to_argparser,
)
from core.sample_utils_two_cls import (
    get_DiME_iterative_sampling,
    clean_class_cond_fn,
    clean_multiclass_cond_fn,
    clean_softmax_cond_fn,
    dist_cond_fn,
    ImageSaver,
    SlowSingleLabel,
    Normalizer,
    load_from_DDP_model,
    PerceptualLoss,
    X_T_Saver,
    Z_T_Saver,
    ChunkedDataset,
)
from core.image_datasets_two_cls import CMNIST, MIMIC, ImageDataset
from core.gaussian_diffusion import _extract_into_tensor

import matplotlib
matplotlib.use('Agg')  # to disable display

import yaml
from main_utils_two_cls import (get_data_and_model, get_subgroups, get_subgroup_files, get_celeba_subgroup_files,
                                 load_celeba_classifier, get_parent_samples_for_min_groups, get_parent_samples_for_maj_groups)
from collections import defaultdict
from torch.utils.data import DataLoader

import sys
sys.path.append(".")
from models.mlp import MLP


# =======================================================
# =======================================================
# Functions
# =======================================================
# =======================================================


def create_args():
    defaults = dict(
        clip_denoised=True,
        batch_size=16,
        gpu='0',
        num_batches=50,
        use_train=False,
        dataset='CelebA',
        dataset_name='',  # CelebA variant: celeba, celeba_reduced_1 or celeba_reduced_2
        only_subgroup='',  # e.g. "1,0" generates only that (lbl1, lbl2) target; parents are drawn as in a full run

        # path args
        output_path='',
        classifier_path='',
        classifier_path_lbl1='',  # CelebA: gender classifier
        classifier_path_lbl2='',  # CelebA: hair classifier
        oracle_path='',
        model_path="",
        data_dir="",
        exp_name='',

        # sampling args
        classifier_scale=1.0,
        seed=4,
        query_label=-1,
        target_label=-1,
        use_ddim=False,
        start_step=60,
        use_logits=False,
        use_CELoss=False,
        l1_loss=0.0,
        l2_loss=0.0,
        l_perc=0.0,
        l_perc_layer=1,
        use_sampling_on_x_t=True,
        sampling_scale=1.,  # use this flag to rescale the variance of the noise
        guided_iterations=9999999,  # set a high number to do all iteration in a guided way

        # misc args
        num_chunks=1,
        chunk=0,
        save_x_t=False,
        save_z_t=False,
        save_images=True,
        cf_type='inferred_z',
        category='same_lbl1',
        generate_for='minority',
        lbl1_count=10,
        lbl2_count=10,
        per_subgroup_count=250,
        n_subgroups=90 #considering only minority
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser.parse_args()


# =======================================================
# =======================================================
# Main
# =======================================================
# =======================================================


def main():

    args = create_args()
    print(args)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    os.makedirs(osp.join(args.output_path, 'Results', args.exp_name),
                exist_ok=True)

    # Set seeds
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    # ========================================
    # Load Dataset
    generate_for = args.generate_for
    per_subgroup_count = int(args.per_subgroup_count)

    if args.dataset == 'CMNIST' and "Balanced" in args.data_dir:
        data_dir = os.path.join(args.data_dir, "train_dataset")
    else:
        data_dir = os.path.join(args.data_dir, "train")

    maj_subgroup, min_subgroups = get_subgroups(args.lbl1_count, args.lbl2_count)

    def collect_files(subgroups):
        if args.dataset == 'CelebA':
            return get_celeba_subgroup_files(subgroups, args.data_dir, args.dataset_name, args.image_size)
        return get_subgroup_files(subgroups, data_dir)

    if generate_for == "minority":
        maj_subgroup = collect_files(maj_subgroup)
        if args.dataset == 'CMNIST' and "Balanced" in args.data_dir:
            maj_subgroup = get_subgroup_files(maj_subgroup, "/home/all_data/cmnist/5pct/train/")
        
        get_parent_samples_for_min_groups(maj_subgroup, 
                        min_subgroups, 
                        per_subgroup_count, 
                        same_lbl2=args.category=='same_lbl2')
        generating_subgroups = min_subgroups
    elif generate_for == "majority":
        min_subgroups = collect_files(min_subgroups)
        get_parent_samples_for_maj_groups(maj_subgroup, 
                        min_subgroups, 
                        per_subgroup_count, 
                        same_lbl2=args.category=='same_lbl2')
        generating_subgroups = maj_subgroup

    # With only_subgroup, images are numbered from where this target starts in a full run, so separate jobs for the
    # targets of one direction can share an output folder without overwriting each other's files.
    start_idx, run_tag = 0, ''
    if args.only_subgroup:
        key = tuple(int(v) for v in args.only_subgroup.split(','))
        keys = list(generating_subgroups)
        start_idx = sum(len(generating_subgroups[k]) for k in keys[:keys.index(key)])
        generating_subgroups = {key: generating_subgroups[key]}
        run_tag = f'{generate_for}_{key[0]}-{key[1]}_'

    # ========================================
    # load models

    print('Loading Model and diffusion model')
    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    checkpoint = torch.load(args.model_path, map_location=torch.device('cuda'))
    model.load_state_dict(checkpoint)
    model.to(dist_util.dev())
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    def model_fn(x, t, y=None):
        # assert y is not None
        return model(x, t, y if args.class_cond else None)
    
    print('-------Loading Classifier--------')
    classifier_scale = float(args.classifier_scale)
    if args.dataset == 'CelebA':
        class_grad_fn = clean_softmax_cond_fn
        class_grad_kwargs1 = {'classifier': load_celeba_classifier(args.classifier_path_lbl1, dist_util.dev(), 'gender'),
                              's': classifier_scale}
        class_grad_kwargs2 = {'classifier': load_celeba_classifier(args.classifier_path_lbl2, dist_util.dev(), 'hair'),
                              's': classifier_scale}
    else:
        with open(args.classifier_path, 'r') as file:
            try:
                config = yaml.safe_load(file)
            except yaml.YAMLError as exc:
                print(exc)
        n_classes = config['vae_cls_params']['n_classes']
        latent_dim = config['vae_cls_params']['latent_dim']
        lbl1_classifier_feature_extractor, lbl2_classifier_feature_extractor = get_data_and_model(config, dist_util.dev())
        lbl1_classifier_feature_extractor.eval()
        lbl2_classifier_feature_extractor.eval()
        lbl1_classifier = MLP(latent_dim, n_classes).to(dist_util.dev())
        lbl2_classifier = MLP(latent_dim, n_classes).to(dist_util.dev())
        lbl1_cls_path=config['test_checkpoints']['lbl1_cls']
        lbl2_cls_path=config['test_checkpoints']['lbl2_cls']
        lbl1_classifier.load_state_dict(torch.load(lbl1_cls_path))
        lbl2_classifier.load_state_dict(torch.load(lbl2_cls_path))
        lbl1_classifier.eval()
        lbl2_classifier.eval()
        class_grad_fn = clean_multiclass_cond_fn
        class_grad_kwargs1 = {'classifier_feature_extractor': lbl1_classifier_feature_extractor,
                              'classifier': lbl1_classifier,
                              's': classifier_scale,
                              'use_logits': args.use_logits,
                              'use_CELoss': args.use_CELoss}
        class_grad_kwargs2 = {'classifier_feature_extractor': lbl2_classifier_feature_extractor,
                              'classifier': lbl2_classifier,
                              's': classifier_scale,
                              'use_logits': args.use_logits,
                              'use_CELoss': args.use_CELoss}

    # Saving config
    os.makedirs(args.output_path, exist_ok=True)
    output_file = os.path.join(args.output_path, f"{run_tag}args.txt")
    with open(output_file, "w") as f:
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")

    # ========================================
    # Distance losses

    if args.l_perc != 0:
        print('Loading Perceptual Loss')
        vggloss = PerceptualLoss(layer=args.l_perc_layer,
                                 c=args.l_perc).to(dist_util.dev())
        vggloss.eval()
    else:
        vggloss = None

    # ========================================
    # get custom function for the forward phase
    # and other variables of interest

    sample_fn = get_DiME_iterative_sampling(use_sampling=args.use_sampling_on_x_t)

    x_t_saver = X_T_Saver(args.output_path, args.exp_name) if args.save_x_t else None
    z_t_saver = Z_T_Saver(args.output_path, args.exp_name) if args.save_z_t else None
    save_imgs = ImageSaver(args.output_path, args.exp_name, extention='.png', cf_type=args.cf_type) if args.save_images else None

    current_idx = 0
    start_time = time()

    stats = {
        'n': 0,
        'target_lbl1': [],
        'target_lbl2': []
    }

    print('Starting Image Generation')
    batch_size = args.batch_size
    idx=0
    all_indexes = range(start_idx, start_idx + per_subgroup_count*args.n_subgroups)
    for _, sub_group in enumerate(generating_subgroups.keys()):
        print(f"processing subgroup {sub_group}...")
        if args.dataset == 'CMNIST':
            dataset = CMNIST(data_dir=args.data_dir,
                            partition='train' if args.use_train else 'val',
                            query_label=args.query_label,
                            customized_path_list=generating_subgroups[sub_group])
        elif args.dataset == 'MIMIC':
            dataset = MIMIC(data_dir=args.data_dir,
                        partition='train' if args.use_train else 'val',
                        query_label=args.query_label,
                        customized_path_list=generating_subgroups[sub_group])
        elif args.dataset == 'CelebA':
            dataset = ImageDataset(args.image_size, generating_subgroups[sub_group], random_flip=False)
        train_dl = DataLoader(dataset, shuffle=False, batch_size=batch_size, num_workers= 2)
        target_lbl = torch.tensor(sub_group).repeat(batch_size,1).to(dist_util.dev())
        target_lbl1 = target_lbl[:,0]
        target_lbl2 = target_lbl[:,1]

        for batch_idx, (img, _) in enumerate(train_dl):
            indexes = all_indexes[0+batch_size*idx : batch_size+batch_size*idx]
            source_paths = generating_subgroups[sub_group][batch_idx*batch_size : batch_idx*batch_size + img.size(0)]

            img = img.to(dist_util.dev())
            I = (img / 2) + 0.5
            t = torch.zeros(img.size(0), device=dist_util.dev(),
                            dtype=torch.long)

            t = torch.ones_like(t) * (args.start_step-1)

            # add noise to the input image 
            noise_img = diffusion.q_sample(img, t)

            transformed = torch.zeros(batch_size).bool().to(dist_util.dev())

            # choose the target label
            model_kwargs = {}

            # sample image from the noisy_img
            cfs, xs_t_s, zs_t_s, all_cls_loss = sample_fn(
                diffusion,
                model_fn,
                img[~transformed, ...].shape,
                args.start_step,
                img[~transformed, ...],
                t,
                z_t=noise_img[~transformed, ...],
                clip_denoised=args.clip_denoised,
                model_kwargs=model_kwargs,
                device=dist_util.dev(),
                class_grad_fn=class_grad_fn,
                class_grad_kwargs1={**class_grad_kwargs1, 'y': target_lbl1[~transformed]},
                class_grad_kwargs2={**class_grad_kwargs2, 'y': target_lbl2[~transformed]},
                dist_grad_fn=dist_cond_fn,
                dist_grad_kargs={'l1_loss': args.l1_loss,
                                    'l2_loss': args.l2_loss,
                                    'l_perc': vggloss},
                guided_iterations=args.guided_iterations,
                is_x_t_sampling=False
            )
            
            cf = cfs.clone().detach()
            x_t_s = [xp.clone().detach() for xp in xs_t_s]
            z_t_s = [zp.clone().detach() for zp in zs_t_s]

            cf[~transformed] = cfs
            for kdx in range(len(x_t_s)):
                x_t_s[kdx][~transformed] = xs_t_s[kdx]
                z_t_s[kdx][~transformed] = zs_t_s[kdx]
                

            if args.save_x_t:
                x_t_saver(x_t_s, indexes=indexes)

            if args.save_z_t:
                z_t_saver(z_t_s, indexes=indexes)

            with torch.no_grad():
                # process images
                cf = ((cf + 1) * 127.5).clamp(0, 255).to(torch.uint8)
                cf = cf.permute(0, 2, 3, 1)
                cf = cf.contiguous().cpu()

                I = (I * 255).to(torch.uint8)
                I = I.permute(0, 2, 3, 1)
                I = I.contiguous().cpu()

                noise_img = ((noise_img + 1) * 127.5).clamp(0, 255).to(torch.uint8)
                noise_img = noise_img.permute(0, 2, 3, 1)
                noise_img = noise_img.contiguous().cpu()

                # dists
                I_f = (I.to(dtype=torch.float) / 255).view(I.size(0), -1)
                cf_f = (cf.to(dtype=torch.float) / 255).view(I.size(0), -1)
                
                stats['n'] += I.size(0)
                stats['target_lbl1'].append(target_lbl1.detach().cpu())
                stats['target_lbl2'].append(target_lbl2.detach().cpu())

            if args.save_images:
                save_imgs(I.numpy(), cf.numpy(), target_lbl1, target_lbl2, 
                        indexes=np.array(indexes), 
                        source_paths=source_paths,
                        generate_for=generate_for)

            idx+=1

    prefix = f'chunk-{args.chunk}_num-chunks-{args.num_chunks}_' if args.num_chunks != 1 else ''
    prefix = run_tag + prefix
    torch.save(stats, osp.join(args.output_path, 'Results', args.exp_name, prefix + 'stats.pth'))


if __name__ == '__main__':
    main()