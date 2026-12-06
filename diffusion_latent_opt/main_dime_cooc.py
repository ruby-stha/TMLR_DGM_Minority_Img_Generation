"""This file contains the code to do DiME-style latent optimization with an unconditional DDPM for Co-occurrence MNIST"""

import argparse
import csv
import json
import os
import shlex
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(1, str(Path(__file__).resolve().parent.parent))

from core.script_util import add_dict_to_argparser, args_to_dict, create_model_and_diffusion, model_and_diffusion_defaults
from core.sample_utils_two_cls import dist_cond_fn, get_DiME_iterative_sampling
from data.cooccurrence_1x2 import CATEGORIES, assign_parents, test_targets
from GAN_VAE_latent_opt.latent_opt_cooc import load_classifier, to_uint8, write_pngs

MODES = ("random_z",) + CATEGORIES


def read_flags(dm_run_dir: Path) -> dict[str, str]:
    # flags.sh is written by the training script: MODEL_FLAGS, DIFFUSION_FLAGS, TRAIN_FLAGS, DATA_DIR, SEED
    out = {}
    for line in (dm_run_dir / "flags.sh").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = shlex.split(value)[0] if value.strip() else ""
    return out


def load_dm(dm_run_dir: Path, ckpt: str, timestep_respacing: str, device: torch.device):
    flags = read_flags(dm_run_dir)
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, model_and_diffusion_defaults())
    dm_args = parser.parse_args(shlex.split(flags["MODEL_FLAGS"]) + shlex.split(flags["DIFFUSION_FLAGS"])
                                + ["--timestep_respacing", timestep_respacing])
    model, diffusion = create_model_and_diffusion(**args_to_dict(dm_args, model_and_diffusion_defaults().keys()))
    model.load_state_dict(torch.load(dm_run_dir / f"{ckpt}.pt", map_location="cpu"))
    model.to(device).eval()
    return model, diffusion, flags


@torch.enable_grad()
def cooc_cond_fn(x_t, y, encoder, head, s):
    x_in = x_t.detach().float().requires_grad_(True)
    loss = F.cross_entropy(head(encoder(x_in)[0]), y, reduction="none") * s
    return torch.autograd.grad(loss.sum(), x_in)[0], loss.sum()


def target_rows(mode: str, train_csv: str, data_root: Path, keep: list[str], parent_seed: int, max_per_file: int) -> list[dict]:
    if mode == "random_z":
        groups = test_targets(data_root, max_per_file)
    else:
        groups = assign_parents(train_csv, mode, data_root, parent_seed, max_per_file)
    return [r for name in keep for r in groups[name]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dm_run_dir", type=Path, required=True, help="unconditional DDPM run (flags.sh and checkpoints)")
    p.add_argument("--dm_ckpt", default="ema_0.9999_090000")
    p.add_argument("--lbl1_cls_dir", type=Path, required=True, help="train_cls.py run directory of the left-digit classifier")
    p.add_argument("--lbl2_cls_dir", type=Path, required=True, help="train_cls.py run directory of the right-digit classifier")
    p.add_argument("--cls_ckpt", default="best")
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--timestep_respacing", default="200", help="respaced length of the 500-step chain")
    p.add_argument("--start_step", type=int, required=True, help="number of guided steps S (at most the respacing)")
    p.add_argument("--classifier_scale", type=float, required=True)
    p.add_argument("--subsets", type=int, nargs="+", default=[0, 1, 2], help="test_min_subset files to use as targets")
    p.add_argument("--groups", nargs="+", help="target files to run, e.g. maj min_subset0 (default: maj and --subsets); "
                   "used to split one run into several jobs, merged afterwards with merge_dime_parts.py")
    p.add_argument("--max_per_file", type=int, default=0, help=">0 uses only the first rows of each test file (quick checks)")
    p.add_argument("--parent_seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", type=Path, required=True)
    args = p.parse_args()
    if (args.out_dir / "generated.csv").exists():
        raise SystemExit(f"{args.out_dir} already holds generated images")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # forked before any CUDA work so the workers start without a CUDA context
    pool = Pool(len(os.sched_getaffinity(0)))

    model, diffusion, flags = load_dm(args.dm_run_dir, args.dm_ckpt, args.timestep_respacing, device)
    if not 0 < args.start_step <= diffusion.num_timesteps:
        raise SystemExit(f"--start_step must be in 1..{diffusion.num_timesteps}")
    classifiers = [load_classifier(d, args.cls_ckpt, device, torch.float32) for d in (args.lbl1_cls_dir, args.lbl2_cls_dir)]
    sample_fn = get_DiME_iterative_sampling(use_sampling=True)

    def model_fn(x, t, y=None):
        return model(x, t)

    # the diffusion model was trained on <data_root>/splits/train_<split>.csv
    data_root = Path(flags["DATA_DIR"]).resolve().parent.parent
    keep = args.groups or ["maj"] + [f"min_subset{k}" for k in args.subsets]
    rows = target_rows(args.mode, flags["DATA_DIR"], data_root, keep, args.parent_seed, args.max_per_file)
    labels = torch.tensor([[int(r["d1"]), int(r["d2"])] for r in rows])
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    shape_one = (1, 32, 64)
    print(f"device {device}, {args.mode}, {len(rows)} conditions, respacing {args.timestep_respacing}, "
          f"S {args.start_step}, scale {args.classifier_scale}", flush=True)

    out_rows, tasks, guide_hits = [], [], []
    t_start = time.time()
    for start in range(0, len(rows), args.batch_size):
        t0 = time.time()
        batch = rows[start:start + args.batch_size]
        targets = labels[start:start + args.batch_size].to(device)
        n = len(batch)
        t = torch.full((n,), args.start_step - 1, device=device, dtype=torch.long)
        if args.mode == "random_z":
            noise = torch.randn(n, *shape_one, generator=gen).to(device)
            img = diffusion.p_sample_loop(model_fn, (n, *shape_one), noise=noise, device=device, progress=False)
            # with the full chain the guided run restarts from the same noise, as in the CMNIST random_z runs
            z_t = noise if args.start_step == diffusion.num_timesteps else diffusion.q_sample(img, t)
        else:
            parents = np.stack([np.asarray(Image.open(data_root / r["parent_path"]).convert("L")) for r in batch])
            img = torch.from_numpy(parents).float().unsqueeze(1).to(device) / 127.5 - 1
            z_t = diffusion.q_sample(img, t)

        (enc1, head1), (enc2, head2) = classifiers
        cf, _, _, _ = sample_fn(
            diffusion, model_fn, img.shape, args.start_step, img, t, z_t=z_t, clip_denoised=True, model_kwargs={},
            device=device, class_grad_fn=cooc_cond_fn,
            class_grad_kwargs1={"encoder": enc1, "head": head1, "s": args.classifier_scale, "y": targets[:, 0]},
            class_grad_kwargs2={"encoder": enc2, "head": head2, "s": args.classifier_scale, "y": targets[:, 1]},
            dist_grad_fn=dist_cond_fn, dist_grad_kargs={"l1_loss": 0.0, "l2_loss": 0.0, "l_perc": None},
            is_x_t_sampling=False)

        pixels = to_uint8(cf.clamp(-1, 1))
        with torch.no_grad():
            x = torch.from_numpy(pixels).float().unsqueeze(1).to(device) / 127.5 - 1
            guide_pred = torch.stack([head(enc(x)[0], add_noise=False).argmax(1) for enc, head in classifiers], 1)
        guide_hits += (guide_pred == targets).all(1).tolist()
        for i, r in enumerate(batch):
            rel = Path(r["group"], r["pair"], f"img_{int(r['idx']):06d}_{r['d1']}_{r['d2']}.png")
            tasks.append((str(args.out_dir / rel), pixels[i]))
            out_row = {k: r[k] for k in ("idx", "group", "pair", "d1", "d2", "subset")} | {"path": str(rel)}
            if args.mode != "random_z":
                out_row |= {k: r[k] for k in ("parent_idx", "parent_path", "parent_d1", "parent_d2")}
            out_rows.append(out_row | {"guide_pred1": int(guide_pred[i, 0]), "guide_pred2": int(guide_pred[i, 1])})
        write_pngs(tasks, pool)
        tasks = []
        print(f"{start + n}/{len(rows)} conditions, guide success {np.mean(guide_hits[-n:]):.3f}, "
              f"{time.time() - t0:.0f}s", flush=True)

    pool.close()
    pool.join()
    fields = ["idx", "path", "group", "pair", "d1", "d2", "subset"]
    fields += [k for k in out_rows[0] if k not in fields]
    with (args.out_dir / "generated.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    summary = {k: str(v) for k, v in vars(args).items()} | {
        "n_conditions": len(rows), "seconds": round(time.time() - t_start),
        "guide_success": float(np.mean(guide_hits)),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"guide success {summary['guide_success']:.4f}")
    print(f"wrote {len(out_rows)} images and generated.csv to {args.out_dir}")


if __name__ == "__main__":
    main()
