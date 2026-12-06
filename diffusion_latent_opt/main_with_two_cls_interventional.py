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
from core.gaussian_diffusion import _extract_into_tensor

import matplotlib
matplotlib.use('Agg')  # to disable display

import yaml
from main_utils_two_cls import get_data_and_model, load_celeba_classifier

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
        use_train=False,
        dataset='CelebA',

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
        min_guidance_sqrt_alpha=0.0,  # skip guidance where sqrt(alpha_bar_t) is smaller (with a cosine schedule, the first steps)

        # misc args
        num_chunks=1,
        chunk=0,
        save_x_t=False,
        save_z_t=False,
        save_images=True,
        cf_type='random_z',
        lbl1_count=10,
        lbl2_count=10,
        n_channels = 3,
        per_subgroup_count=-1  # -1 keeps the original 10,000 images in total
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
    prefix = f'chunk-{args.chunk}_num-chunks-{args.num_chunks}_' if args.num_chunks != 1 else ''
    output_file = os.path.join(args.output_path, prefix + "args.txt")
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

    start_time = time()

    stats = {
        'n': 0,
        'target_lbl1': [],
        'target_lbl2': []
    }

    print('Starting Image Generation')
    images_to_save = 10000 #25000
    batch_size = args.batch_size
    if args.per_subgroup_count > 0:
        n_subgroups = args.lbl1_count * args.lbl2_count
        # every batch holds batch_size / n_subgroups images of each target, so the counts only come out equal
        # when both divisions are exact
        assert batch_size % n_subgroups == 0 and (args.per_subgroup_count * n_subgroups) % batch_size == 0, \
            f"batch_size {batch_size} must be divisible by {n_subgroups} and divide {args.per_subgroup_count * n_subgroups}"
        images_to_save = args.per_subgroup_count * n_subgroups
    height = args.image_size
    width = args.image_size
    channels = args.n_channels #3

    idx=0
    # chunks of one run write into the same folder, so each takes its own block of image indices
    all_indexes = range(args.chunk * images_to_save, (args.chunk + 1) * images_to_save)
    while images_to_save > 0:
        sup_label  = torch.linspace(0, args.lbl1_count-1, args.lbl1_count, device=dist_util.dev()).view(1,args.lbl1_count)
        sup_label = torch.repeat_interleave(sup_label, batch_size//args.lbl1_count, 0)
        main_label = torch.linspace(0, args.lbl2_count-1, args.lbl2_count, device=dist_util.dev()).view(args.lbl2_count,1)
        main_label = torch.repeat_interleave(main_label, batch_size//args.lbl2_count, 1)
        target_lbl1 = main_label.view(batch_size,).to(int)
        target_lbl2 = sup_label.view(batch_size,).to(int)

        indexes = all_indexes[0+batch_size*idx : batch_size+batch_size*idx]

        noise_img = torch.randn(batch_size, channels, height, width, device=dist_util.dev())
        # Generate samples
        img = diffusion.p_sample_loop(
            model=model,
            shape=(batch_size, channels, height, width),
            noise=noise_img,
            device=dist_util.dev(),
            progress=False
        )
        I = (img.clamp(-1, 1) + 1) / 2
        
        t = torch.zeros(img.size(0), device=dist_util.dev(),
                        dtype=torch.long)

        t = torch.ones_like(t) * args.start_step

        transformed = torch.zeros(args.batch_size).bool().to(dist_util.dev())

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
            min_sqrt_alpha=args.min_guidance_sqrt_alpha,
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

            stats['n'] += I.size(0)
            stats['target_lbl1'].append(target_lbl1.detach().cpu())
            stats['target_lbl2'].append(target_lbl2.detach().cpu())

        if args.save_images:
            save_imgs(I.numpy(), cf.numpy(), target_lbl1, target_lbl2, indexes=np.array(indexes))

        idx+=1
        images_to_save-=len(target_lbl1)

    torch.save(stats, osp.join(args.output_path, 'Results', args.exp_name, prefix + 'stats.pth'))


if __name__ == '__main__':
    main()