"""This file contains the code to do conditional generation with GAN and VAE for Co-occurrence MNIST"""

import argparse
import csv
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.cooccurrence_1x2 import CATEGORIES, TEST_FILES, assign_parents, test_targets
from data.label_encoding import encode_labels
from GAN_VAE_latent_opt.latent_opt_cooc import read_run_config, to_uint8, write_pngs
from models.dcgan_models import Generator
from models.VAE.VAEModel.VAEMain import VAEMain

MODES = ("random",) + CATEGORIES
FIELDS = ["idx", "path", "group", "pair", "d1", "d2", "subset"]
PARENT_FIELDS = ["parent_idx", "parent_path", "parent_d1", "parent_d2"]


def load_model(run_dir: Path, ckpt: str, device: torch.device) -> tuple[dict, torch.nn.Module, torch.nn.Module | None, int]:
    """Returns the run config, the decoder (GAN generator or VAE decoder), the VAE encoder (None for a GAN) and the size of z."""
    config = read_run_config(run_dir)
    if "vae_cls_params" in config:
        params = config["vae_cls_params"]
        if not params["use_labels"]:
            raise SystemExit(f"{run_dir} is an unconditional VAE; use latent optimization instead")
        vae = VAEMain(**params)
        vae.load_state_dict(torch.load(run_dir / "checkpoints" / f"vae_chkpoint_{ckpt}.ckpt", map_location="cpu", weights_only=True))
        vae.to(device).eval().requires_grad_(False)
        return config, vae.decoder, vae.encoder, params["latent_dim"]
    data, model = config["dataset"], config["model"]
    if not model["use_labels"]:
        raise SystemExit(f"{run_dir} is an unconditional GAN; use latent optimization instead")
    generator = Generator(model["hidden_dim"] + model["num_label_channels"], out_channels=data["in_channels"],
                          img_size=tuple(data["img_size"]))
    path = run_dir / "checkpoints" / ("g-last.pth" if ckpt == "last" else f"gen_{ckpt}.pth")
    generator.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    generator.to(device).eval().requires_grad_(False)
    return config, generator, None, model["hidden_dim"]


def label_settings(config: dict) -> tuple[str, int]:
    if "vae_cls_params" in config:
        return config["vae_cls_params"].get("label_encoding", "raw"), config["data_params"]["n_classes"]
    return config["model"].get("label_encoding", "raw"), config["dataset"]["num_classes"]


@torch.no_grad()
def generate_random(decoder: torch.nn.Module, latent_dim: int, cond: torch.Tensor, gen: torch.Generator, batch_size: int,
                    label_encoding: str, n_classes: int, device: torch.device) -> np.ndarray:
    out = []
    for labels in cond.split(batch_size):
        labels = encode_labels(labels.to(device), label_encoding, n_classes)
        z = torch.randn(len(labels), latent_dim, device=device, generator=gen)
        out.append(decoder(torch.cat((z, labels), dim=1)).clamp(-1, 1).cpu())
    return to_uint8(torch.cat(out))


@torch.no_grad()
def generate_counterfactual(encoder: torch.nn.Module, decoder: torch.nn.Module, parents: np.ndarray, parent_labels: torch.Tensor,
                            target_labels: torch.Tensor, batch_size: int, label_encoding: str, n_classes: int,
                            device: torch.device) -> np.ndarray:
    """Encode each parent with its own labels and decode the posterior mean with the target labels."""
    out = []
    for start in range(0, len(parents), batch_size):
        x = torch.from_numpy(parents[start:start + batch_size]).to(device).float().unsqueeze(1) / 127.5 - 1
        c_parent = encode_labels(parent_labels[start:start + batch_size].to(device), label_encoding, n_classes)
        c_target = encode_labels(target_labels[start:start + batch_size].to(device), label_encoding, n_classes)
        maps = c_parent.view(-1, c_parent.size(1), 1, 1).expand(-1, -1, *x.shape[-2:])
        mu, _ = encoder(torch.cat((x, maps), dim=1))
        out.append(decoder(torch.cat((mu, c_target), dim=1)).clamp(-1, 1).cpu())
    return to_uint8(torch.cat(out))


def _read_png(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def write_folder(out_dir: Path, rows: list[dict], pixels: np.ndarray, fields: list[str], pool: Pool) -> None:
    tasks, out_rows = [], []
    for r, img in zip(rows, pixels):
        rel = Path(r["group"], r["pair"], f"img_{int(r['idx']):06d}_{r['d1']}_{r['d2']}.png")
        tasks.append((str(out_dir / rel), img))
        out_rows.append({k: (str(rel) if k == "path" else r[k]) for k in fields})
    write_pngs(tasks, pool)
    with (out_dir / "generated.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"wrote {len(out_rows)} images and generated.csv to {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", type=Path, help="train_dcgan.py or train_vae.py run directory of a conditional model")
    p.add_argument("--ckpt", required=True, help="epochN, best or last")
    p.add_argument("--modes", nargs="+", default=["random"], choices=MODES,
                   help="random for GAN and VAE; the counterfactual modes need the VAE encoder")
    p.add_argument("--seed", type=int, help="seed of z for random generation; default: the model's training seed")
    p.add_argument("--parent-seed", type=int, default=0, help="seed of the parent draw for the counterfactual modes")
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--max-per-file", type=int, default=0, help=">0 generates only the first rows of each test file (quick checks)")
    p.add_argument("--out-root", type=Path, help="folder for the output folders; default: the run directory")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # forked before any CUDA work so the workers start without a CUDA context
    pool = Pool(len(os.sched_getaffinity(0)))
    config, decoder, encoder, latent_dim = load_model(args.run_dir, args.ckpt, device)
    if encoder is None and set(args.modes) & set(CATEGORIES):
        raise SystemExit("counterfactual generation needs an encoder; this run is a GAN")
    label_encoding, n_classes = label_settings(config)
    data_params = config.get("data_params", config.get("dataset"))
    data_root = Path(data_params["data_root"])
    out_root = args.out_root or args.run_dir

    for mode in args.modes:
        if mode == "random":
            out_dir = out_root / f"generated_{args.ckpt}"
        else:
            suffix = f"_p{args.parent_seed}" if args.parent_seed else ""
            out_dir = out_root / f"inferred_{mode}_{args.ckpt}{suffix}"
        if (out_dir / "generated.csv").exists():
            print(f"{out_dir} already holds generated images; skipping {mode}", flush=True)
            continue

        if mode == "random":
            seed = args.seed
            if seed is None:
                seed = config["experiment_params"]["manual_seed"] if "experiment_params" in config else config["train"]["seed"]
            gen = torch.Generator(device=device).manual_seed(seed)
            groups = test_targets(data_root, args.max_per_file)
            rows, pixels = [], []
            for name in TEST_FILES:
                cond = torch.tensor([[int(r["d1"]), int(r["d2"])] for r in groups[name]], dtype=torch.float32)
                pixels.append(generate_random(decoder, latent_dim, cond, gen, args.batch_size, label_encoding, n_classes, device))
                rows += groups[name]
            print(f"== random: seed {seed}, {len(rows)} conditions -> {out_dir}", flush=True)
            write_folder(out_dir, rows, np.concatenate(pixels), FIELDS, pool)
        else:
            groups = assign_parents(data_params["train_data_path"], mode, data_root, args.parent_seed, args.max_per_file)
            rows = [r for name in TEST_FILES for r in groups[name]]
            parents = np.stack(pool.map(_read_png, [str(data_root / r["parent_path"]) for r in rows], chunksize=256))
            parent_labels = torch.tensor([[int(r["parent_d1"]), int(r["parent_d2"])] for r in rows])
            target_labels = torch.tensor([[int(r["d1"]), int(r["d2"])] for r in rows])
            print(f"== {mode}: parent seed {args.parent_seed}, {len(rows)} conditions -> {out_dir}", flush=True)
            pixels = generate_counterfactual(encoder, decoder, parents, parent_labels, target_labels, args.batch_size,
                                             label_encoding, n_classes, device)
            write_folder(out_dir, rows, pixels, FIELDS + PARENT_FIELDS, pool)

    pool.close()
    pool.join()


if __name__ == "__main__":
    main()
