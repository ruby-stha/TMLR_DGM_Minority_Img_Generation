"""This file contains the code to do conditional generation with the conditional diffusion model for Co-occurrence MNIST
"""

import argparse
import csv
import os
import shlex
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from resample import create_named_schedule_sampler
from script_util import add_dict_to_argparser, args_to_dict, create_model_and_diffusion, model_and_diffusion_defaults

sys.path.insert(1, str(Path(__file__).resolve().parents[2]))

from data.cooccurrence_1x2 import CATEGORIES, TEST_FILES, assign_parents, test_targets
from GAN_VAE_latent_opt.latent_opt_cooc import to_uint8, write_pngs

MODES = ("random",) + CATEGORIES
IMG_SHAPE = (1, 32, 64)
FIELDS = ["idx", "path", "group", "pair", "d1", "d2", "subset"]
PARENT_FIELDS = ["parent_idx", "parent_path", "parent_d1", "parent_d2", "noise_t"]


def read_flags(run_dir: Path) -> argparse.Namespace:
    # flags.sh is written by scripts/train_cooc.sh: MODEL_FLAGS, DIFFUSION_FLAGS, DATA_FLAGS, ...
    flags = {}
    for line in (run_dir / "flags.sh").read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            flags[key.strip()] = shlex.split(value)[0] if value.strip() else ""
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, model_and_diffusion_defaults() | {"data_dir": "", "seed": 0})
    args, _ = parser.parse_known_args(shlex.split(flags["MODEL_FLAGS"]) + shlex.split(flags["DIFFUSION_FLAGS"])
                                      + shlex.split(flags["DATA_FLAGS"]))
    return args


def load_model(flags: argparse.Namespace, ckpt_path: Path, device: torch.device):
    model, diffusion = create_model_and_diffusion(**args_to_dict(flags, model_and_diffusion_defaults().keys()))
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    return model.to(device).eval(), diffusion


def _read_png(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def write_folder(out_dir: Path, rows: list[dict], pixels: np.ndarray, extra: list[dict], fields: list[str], pool: Pool) -> None:
    tasks, out_rows = [], []
    for r, img, e in zip(rows, pixels, extra):
        rel = Path(r["group"], r["pair"], f"img_{int(r['idx']):06d}_{r['d1']}_{r['d2']}.png")
        tasks.append((str(out_dir / rel), img))
        out_rows.append({k: r.get(k) for k in fields} | {"path": str(rel)} | e)
    write_pngs(tasks, pool)
    with (out_dir / "generated.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"wrote {len(out_rows)} images and generated.csv to {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="training run directory (flags.sh and checkpoints)")
    p.add_argument("--ckpt", default="ema_0.9999_090000")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--seed", type=int, help="sampling seed of the random mode; default: the model's training seed")
    p.add_argument("--cf_seed", type=int, default=0, help="seed of t and the noise in the counterfactual modes")
    p.add_argument("--parent_seed", type=int, default=0, help="seed of the parent draw for the counterfactual modes")
    p.add_argument("--batch_size", type=int, default=500)
    p.add_argument("--max_per_file", type=int, default=0, help=">0 generates only the first rows of each test file (quick checks)")
    p.add_argument("--out_root", type=Path, help="folder for the output folders; default: the run directory")
    args = p.parse_args()

    flags = read_flags(args.run_dir)
    data_root = Path(flags.data_dir).resolve().parent.parent
    out_root = args.out_root or args.run_dir
    suffix = f"_p{args.parent_seed}" if args.parent_seed else ""
    out_dirs = {m: out_root / (f"generated_{args.ckpt}" if m == "random" else f"inferred_{m}_{args.ckpt}{suffix}")
                for m in args.modes}
    # the counterfactual modes share one random stream, so a skipped mode would change the ones after it
    done = [str(d) for d in out_dirs.values() if (d / "generated.csv").exists()]
    if done:
        raise SystemExit(f"already holds generated images: {', '.join(done)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # forked before any CUDA work so the workers start without a CUDA context
    pool = Pool(len(os.sched_getaffinity(0)))
    ckpt_path = args.run_dir / f"{args.ckpt}.pt"

    if "random" in args.modes:
        seed = flags.seed if args.seed is None else args.seed
        # seeded before the model is built, since weight init draws from the same generator
        torch.manual_seed(seed)
        np.random.seed(seed)
        model, diffusion = load_model(flags, ckpt_path, device)
        groups = test_targets(data_root, args.max_per_file)
        rows, pixels = [], []
        print(f"== random: seed {seed} -> {out_dirs['random']}", flush=True)
        for name in TEST_FILES:
            labels = torch.tensor([[int(r["d1"]), int(r["d2"])] for r in groups[name]])
            for y in labels.split(args.batch_size):
                with torch.no_grad():
                    sample = diffusion.p_sample_loop(model, (len(y), *IMG_SHAPE), clip_denoised=True,
                                                     model_kwargs={"y": y.to(device)})
                pixels.append(to_uint8(sample))
            rows += groups[name]
            print(f"{name}: {len(groups[name])} images", flush=True)
        write_folder(out_dirs["random"], rows, np.concatenate(pixels), [{}] * len(rows), FIELDS, pool)

    categories = [m for m in CATEGORIES if m in args.modes]
    if categories:
        torch.manual_seed(args.cf_seed)
        np.random.seed(args.cf_seed)
        model, diffusion = load_model(flags, ckpt_path, device)
        schedule_sampler = create_named_schedule_sampler("uniform", diffusion)
        for mode in categories:
            groups = assign_parents(flags.data_dir, mode, data_root, args.parent_seed, args.max_per_file)
            rows = [r for name in TEST_FILES for r in groups[name]]
            parents = np.stack(pool.map(_read_png, [str(data_root / r["parent_path"]) for r in rows], chunksize=256))
            targets = torch.tensor([[int(r["d1"]), int(r["d2"])] for r in rows])
            print(f"== {mode}: parent seed {args.parent_seed}, {len(rows)} conditions -> {out_dirs[mode]}", flush=True)
            pixels, noise_t = [], []
            for start in range(0, len(rows), args.batch_size):
                x = torch.from_numpy(parents[start:start + args.batch_size]).float().unsqueeze(1).div(127.5).sub(1).to(device)
                y = targets[start:start + args.batch_size].to(device)
                t, _ = schedule_sampler.sample(len(x), device)
                with torch.no_grad():
                    sample = diffusion.p_sample_loop(model, (len(x), *IMG_SHAPE), noise=diffusion.q_sample(x, t),
                                                     clip_denoised=True, model_kwargs={"y": y})
                pixels.append(to_uint8(sample))
                noise_t += t.tolist()
                print(f"{mode}: {start + len(x)}/{len(rows)} images", flush=True)
            write_folder(out_dirs[mode], rows, np.concatenate(pixels), [{"noise_t": t} for t in noise_t],
                         FIELDS + PARENT_FIELDS, pool)

    pool.close()
    pool.join()


if __name__ == "__main__":
    main()
