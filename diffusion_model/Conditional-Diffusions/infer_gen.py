import os
from image_datasets import CELEBA_DATASETS
from image_datasets_v2 import load_data_sample, load_data_sample_celeba
import argparse
from resample import create_named_schedule_sampler
from script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)
import dist_util, logger
import functools
from utils import ( get_subgroups, 
    get_subgroup_files,  
    get_celeba_subgroup_files,
    get_parent_samples, 
    get_parent_samples_maj)
import torch as th
import torch.distributed as dist
import numpy as np
import random

# Code was initially written for Colored-MNIST, and the naming conventions include its attributes. So, Color denotes lbl2 and Digit denotes lbl1. 
# For CelebA, Digit is gender (0 male, 1 female) and Color is hair (0 black, 1 blond).
def create_argparser():
    defaults = dict(
        data_dir="",
        schedule_sampler="uniform",
        lr=1e-4,
        weight_decay=0.05,
        lr_anneal_steps=0,
        batch_size=32,
        microbatch=-1,  # -1 disables microbatches
        ema_rate="0.9999",  # comma-separated list of EMA values
        log_interval=10,
        save_interval=10000,
        resume_checkpoint="",
        use_fp16=False,
        fp16_scale_growth=1e-3,
        model_path="",
        clip_denoised=True,
        use_ddim=False,
        save_dir="",
        seed=42,
        color_cf=True,
        sample_count=250,
        dataset_name=None,
        split="train",  # CelebA only
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


def infer_generations(model, diffusion, schedule_sampler, args, logger, sub_groups):

    is_celeba = args.dataset_name in CELEBA_DATASETS

    for sub_group in sub_groups.keys():

        if len(sub_groups[sub_group]) < args.batch_size:
            logger.log(f"skipping {sub_group}: {len(sub_groups[sub_group])} parents < batch_size {args.batch_size}")
            continue

        if is_celeba:
            data = load_data_sample_celeba(sub_groups[sub_group], args.batch_size, args.image_size)
        else:
            data = load_data_sample(
                    sub_groups[sub_group], 
                    args.batch_size, 
                    args.image_size, 
                    args.class_cond,
                    False,
                    args.img_channels)

        for batch_idx, (images, cond) in enumerate(data):

            t, weights = schedule_sampler.sample(images.shape[0], dist_util.dev())

            print("Sampling Samples To: Lbl1: {0}, Lbl2:{1}".format(sub_group[0], sub_group[1]))

            diffused_samples = diffusion.q_sample(images.to(dist_util.dev()), t)
            
            model_kwargs = {}

            color_tensor = th.full((args.batch_size, 1), sub_group[1], device='cuda')  
            digit_tensor = th.full((args.batch_size, 1), sub_group[0], device='cuda') 
            concat_tensor = th.cat((color_tensor, digit_tensor), dim=1)

            model_kwargs["y"] = concat_tensor.to(th.int64)

            all_images = []
            all_labels = []

            sample_fn = (
                    diffusion.p_sample_loop if not args.use_ddim else diffusion.ddim_sample_loop
                )

            sample = sample_fn(
                        model,
                        (args.batch_size, args.img_channels, args.image_size, args.image_size),
                        noise=diffused_samples,
                        clip_denoised=args.clip_denoised,
                        model_kwargs=model_kwargs,
                        )

            sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
            sample = sample.permute(0, 2, 3, 1)
            sample = sample.contiguous()

            gathered_samples = [th.zeros_like(sample) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered_samples, sample)  # gather not supported with NCCL
            all_images.extend([sample.cpu().numpy() for sample in gathered_samples])
            
            gathered_labels = [
                th.zeros_like(model_kwargs["y"]) for _ in range(dist.get_world_size())
            ]

            dist.all_gather(gathered_labels, model_kwargs["y"])
            all_labels = [labels.cpu().numpy() for labels in gathered_labels]

            arr = np.array(all_images)
            arr = arr.reshape(args.batch_size, args.image_size, args.image_size, args.img_channels)

            shape_str = "x".join([str(x) for x in arr.shape])

            if is_celeba:
                dst_name = "same_hair_changed_gender" if args.color_cf else "same_gender_changed_hair"
                file_tag = f"_gender{sub_group[0]}_hair{sub_group[1]}"
            else:
                dst_name = "same_color_changed_digit" if args.color_cf else "same_digit_changed_color"
                file_tag = ""

            dst_root = os.path.join(logger.get_dir(), dst_name)
            os.makedirs(dst_root, exist_ok=True)
            idx = len(os.listdir(dst_root))
            out_path = os.path.join(dst_root, f"infer_samples_{idx}{file_tag}_{shape_str}.npz")

            logger.log(f"saving to {out_path}")

            os.makedirs(os.path.dirname(out_path), exist_ok=True)

            # arr_0: generated images, arr_1: parent labels, arr_2: target labels; CelebA also keeps the parent images
            extra = []
            if is_celeba:
                extra.append(((images + 1) * 127.5).clamp(0, 255).to(th.uint8).permute(0, 2, 3, 1).numpy())
            if args.class_cond:
                np.savez(out_path, arr, cond['y'], concat_tensor.cpu(), *extra)
            else:
                np.savez(out_path, arr, *extra)
            
            all_images.clear()
            all_labels.clear()


def main():

    args = create_argparser().parse_args()

    os.environ['PYTHONHASHSEED'] = str(args.seed)
    th.manual_seed(args.seed)
    th.cuda.manual_seed(args.seed)
    th.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    dist_util.setup_dist()
    logger.configure()

    logger.log("creating model and diffusion...")

    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )

    model.load_state_dict(
        dist_util.load_state_dict(args.model_path, map_location="cpu")
    )

    model.to(dist_util.dev())
    model.eval()

    schedule_sampler = create_named_schedule_sampler(args.schedule_sampler, diffusion)

    is_celeba = args.dataset_name in CELEBA_DATASETS

    def collect_subgroup_files(subgroups):
        if is_celeba:
            return get_celeba_subgroup_files(subgroups, args.data_dir, args.dataset_name, args.split)
        return get_subgroup_files(subgroups, args.data_dir)

    # Majority ------> Minority 

    maj_subgroups, min_subgroups = get_subgroups(args.num_classes)

    maj_subgroups = collect_subgroup_files(maj_subgroups)

    if not is_celeba and args.data_dir.split('/')[-2] == "Balanced":
        if "mimic" in args.data_dir:
            maj_subgroups = get_subgroup_files(maj_subgroups, "mimic_64_all_ratios/5pct/")
        else:
            maj_subgroups = get_subgroup_files(maj_subgroups, "/shared/datasets/CMnist/5pct/")
        
    get_parent_samples(maj_subgroups, min_subgroups, args.sample_count, args.color_cf)
    
    infer_generations(model, diffusion, schedule_sampler, args, logger, min_subgroups)

    maj_subgroups, min_subgroups = get_subgroups(args.num_classes)

    min_subgroups = collect_subgroup_files(min_subgroups)

    get_parent_samples_maj(maj_subgroups, min_subgroups, args.sample_count, args.num_classes, args.color_cf)

    infer_generations(model, diffusion, schedule_sampler, args, logger, maj_subgroups)


if __name__ == "__main__":
    main()

