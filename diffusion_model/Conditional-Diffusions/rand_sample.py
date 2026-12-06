import argparse
import os

import numpy as np
import torch as th
import torch.distributed as dist
import random

import dist_util, logger
from script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)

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

    logger.log("sampling...")

    digit_labels = [i for i in range(args.num_classes)]
    color_labels = [i for i in range(args.num_classes)]

    all_images = []
    all_labels = []

    sample_count = args.sample_count

    total_sample_labels = th.empty(size=(0, 2), device='cuda')

    for attr2 in digit_labels:
        for attr1 in color_labels:

            color_tensor = th.full((sample_count, 1), attr1, device='cuda')  
            digit_tensor = th.full((sample_count, 1), attr2, device='cuda')  

            concat_tensor = th.cat((color_tensor, digit_tensor), dim=1)
        
            total_sample_labels = th.cat((concat_tensor, total_sample_labels), dim=0)

    total_sample_labels = total_sample_labels.to(th.int64)
    
    total_sample_count = total_sample_labels.shape[0]


    num_batches = int(total_sample_labels.shape[0] / args.batch_size)

    sample_fn = (
            diffusion.p_sample_loop if not args.use_ddim else diffusion.ddim_sample_loop
        )

    for i in range(num_batches):

        model_kwargs = {}

        start_idx = i * args.batch_size
        end_idx = start_idx + args.batch_size

        batch = total_sample_labels[start_idx:end_idx]

        model_kwargs["y"] = batch

        sample = sample_fn(
            model,
            (args.batch_size, args.img_channels, args.image_size, args.image_size),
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
            th.zeros_like(batch) for _ in range(dist.get_world_size())
        ]
        dist.all_gather(gathered_labels, batch)
        all_labels.extend([labels.cpu().numpy() for labels in gathered_labels])

        logger.log(f"created {len(all_images) * args.batch_size} samples")

        if (len(all_images) * args.batch_size) == sample_count:

            arr = np.concatenate(all_images, axis=0)

            label_arr = np.concatenate(all_labels, axis=0)

            if dist.get_rank() == 0:
                shape_str = "x".join([str(x) for x in arr.shape])

                out_path = os.path.join(logger.get_dir(), f"samples_{len(os.listdir(logger.get_dir()))}_{shape_str}.npz")

                logger.log(f"saving to {out_path}")
                if args.class_cond:
                    np.savez(out_path, arr, label_arr)
                else:
                    np.savez(out_path, arr)

                all_images.clear()
                all_labels.clear()

    # leftovers only exist when sample_count is not a multiple of batch_size
    if all_images:
        arr = np.concatenate(all_images, axis=0)
        arr = arr[: total_sample_count]

        label_arr = np.concatenate(all_labels, axis=0)
        label_arr = label_arr[: total_sample_count]

        if dist.get_rank() == 0:
            shape_str = "x".join([str(x) for x in arr.shape])
            out_path = os.path.join(logger.get_dir(), f"samples_{shape_str}.npz")
            logger.log(f"saving to {out_path}")
            if args.class_cond:
                np.savez(out_path, arr, label_arr)
            else:
                np.savez(out_path, arr)

    dist.barrier()
    logger.log("sampling complete")


def create_argparser():
    defaults = dict(
        clip_denoised=True,
        num_samples=10000,
        batch_size=32,
        use_ddim=False,
        model_path="",
        seed=42,
        sample_count=250,
        dataset_name=None,
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
