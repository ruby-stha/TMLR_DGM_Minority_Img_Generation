"""This file contains the code to do latent optimizaton with VAE for Co-occurrence MNIST"""

import argparse
import csv
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.cooccurrence_1x2 import CATEGORIES, TEST_FILES, assign_parents, test_targets
from GAN_VAE_latent_opt.latent_opt_cooc import DTYPES, read_run_config, to_uint8, write_pngs, write_stats
from models.mlp import MLP
from models.VAE.VAEModel.VAEMain import VAEMain

MODES = ("random",) + CATEGORIES


def load_vae(run_dir: Path, vae_ckpt: str, cls_ckpt: str, device: torch.device, dtype: torch.dtype) -> tuple[VAEMain, list[MLP], dict]:
    config = read_run_config(run_dir)
    params = config["vae_cls_params"]
    if params["use_labels"] or not params.get("add_classifier_branch"):
        raise SystemExit(f"{run_dir} must be an unconditional VAE trained with add_classifier_branch: True")
    vae = VAEMain(**params)
    vae.load_state_dict(torch.load(run_dir / "checkpoints" / f"vae_chkpoint_{vae_ckpt}.ckpt", map_location="cpu", weights_only=True))
    vae.to(device=device, dtype=dtype).eval().requires_grad_(False)
    heads = []
    for key in ("lbl1", "lbl2"):
        head = MLP(params["latent_dim"], config["data_params"]["n_classes"])
        head.load_state_dict(torch.load(run_dir / "checkpoints" / f"{key}_cls_chkpoint_{cls_ckpt}.ckpt", map_location="cpu", weights_only=True))
        heads.append(head.to(device=device, dtype=dtype).eval().requires_grad_(False))
    return vae, heads, config


def optimize_latents(
    heads: list[MLP], targets: torch.Tensor, z_init: torch.Tensor, dz_init: torch.Tensor, lr: float, n_steps: int,
    dz_penalty: float = 0.0,
) -> dict[str, torch.Tensor]:
    criterion = torch.nn.CrossEntropyLoss(reduction="none")
    dz = dz_init.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([dz], lr=lr)
    n, device = len(targets), targets.device
    best_conf = torch.zeros(n, dtype=z_init.dtype, device=device)
    both_success = torch.zeros(n, dtype=torch.bool, device=device)
    cell_success = torch.zeros(n, 2, dtype=torch.bool, device=device)
    kept = z_init.clone()

    for _ in range(n_steps):
        optimizer.zero_grad()
        z = z_init + dz
        logits = [head(z) for head in heads]
        loss = sum(criterion(l, targets[:, i]) for i, l in enumerate(logits))
        if dz_penalty:
            loss = loss + dz_penalty * dz.pow(2).sum(1)
        loss.sum().backward()
        optimizer.step()

        with torch.no_grad():
            probs = [l.softmax(1) for l in logits]
            pred = torch.stack([p.argmax(1) for p in probs], 1)
            conf = torch.minimum(*(p.max(1).values for p in probs))
            hit = pred == targets
            success = hit.all(1)
            update = success & (conf >= best_conf)
            kept[update] = z.detach()[update]
            best_conf[update] = conf[update]
            both_success |= success
            cell_success |= hit
            last = z.detach()

    kept[~both_success] = last[~both_success]
    return {"z": kept, "dz_norm": (kept - z_init).norm(dim=1), "both_success": both_success,
            "cell_success": cell_success, "confidence": best_conf}


def target_rows(mode: str, train_csv: str, data_root: Path, parent_seed: int, max_per_file: int) -> list[dict]:
    if mode == "random":
        groups = test_targets(data_root, max_per_file)
    else:
        groups = assign_parents(train_csv, mode, data_root, parent_seed, max_per_file)
    return [r for name in TEST_FILES for r in groups[name]]


def run_mode(mode: str, args: argparse.Namespace, vae: VAEMain, heads: list[MLP], config: dict, pool: Pool,
             device: torch.device, dtype: torch.dtype, seed: int) -> None:
    suffix = f"_p{args.parent_seed}" if mode != "random" and args.parent_seed else ""
    out_dir = (args.out_root or args.vae_run_dir) / f"latent_opt_{args.vae_ckpt}_steps{args.n_steps}_{mode}{suffix}"
    if (out_dir / "generated.csv").exists():
        print(f"{out_dir} already holds generated images; skipping {mode}", flush=True)
        return
    data_root = Path(config["data_params"]["data_root"])
    rows = target_rows(mode, config["data_params"]["train_data_path"], data_root, args.parent_seed, args.max_per_file)
    labels = torch.tensor([[int(r["d1"]), int(r["d2"])] for r in rows])
    latent_dim = config["vae_cls_params"]["latent_dim"]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    print(f"== {mode}: {len(rows)} conditions -> {out_dir}", flush=True)

    out_rows, tasks = [], []
    cell_success = {"lbl1": [], "lbl2": []}
    for n_batches, start in enumerate(range(0, len(rows), args.batch_size), 1):
        t0 = time.time()
        batch_rows = rows[start:start + args.batch_size]
        targets = labels[start:start + args.batch_size].to(device)
        if mode == "random":
            z_init = torch.randn(len(batch_rows), latent_dim, generator=gen, dtype=dtype).to(device)
        else:
            parents = np.stack([np.asarray(Image.open(data_root / r["parent_path"]).convert("L")) for r in batch_rows])
            x = torch.from_numpy(parents).to(device=device, dtype=dtype).unsqueeze(1) / 127.5 - 1
            with torch.no_grad():
                z_init = vae.encoder(x)[0]
        dz_init = (torch.randn(len(batch_rows), latent_dim, generator=gen, dtype=dtype) * 0.01).to(device)
        out = optimize_latents(heads, targets, z_init, dz_init, args.lr, args.n_steps)
        with torch.no_grad():
            pixels = to_uint8(vae.decoder(out["z"]).clamp(-1, 1))
        for i, row in enumerate(batch_rows):
            rel = Path(row["group"], row["pair"], f"img_{int(row['idx']):06d}_{row['d1']}_{row['d2']}.png")
            tasks.append((str(out_dir / rel), pixels[i]))
            out_row = {"idx": row["idx"], "path": str(rel), "group": row["group"], "pair": row["pair"],
                       "d1": row["d1"], "d2": row["d2"], "subset": row["subset"]}
            if mode != "random":
                out_row.update({k: row[k] for k in ("parent_idx", "parent_path", "parent_d1", "parent_d2")})
            out_row.update(guide_success=int(out["both_success"][i]),
                           guide_confidence=round(out["confidence"][i].item(), 6),
                           dz_norm=round(out["dz_norm"][i].item(), 4))
            out_rows.append(out_row)
        cell_success["lbl1"] += out["cell_success"][:, 0].tolist()
        cell_success["lbl2"] += out["cell_success"][:, 1].tolist()
        print(f"{mode}: {start + len(batch_rows)}/{len(rows)} conditions, "
              f"guide success {out['both_success'].float().mean().item():.3f}, {time.time() - t0:.0f}s", flush=True)
        if n_batches % args.write_every == 0:
            write_pngs(tasks, pool)
            tasks = []

    write_pngs(tasks, pool)
    with (out_dir / "generated.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    write_stats(out_dir / "stat.txt", out_rows, cell_success)
    run_info = {k: str(v) for k, v in vars(args).items()} | {"mode": mode, "seed": seed, "out_dir": str(out_dir)}
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")
    print(f"wrote {len(out_rows)} images and generated.csv to {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("vae_run_dir", type=Path, help="train_vae.py run directory of an unconditional VAE with latent heads")
    p.add_argument("--vae-ckpt", default="epoch400", help="best, last or epochN")
    p.add_argument("--cls-ckpt", default="last", help="best or last; must be the same epoch as --vae-ckpt")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--parent-seed", type=int, default=0, help="seed of the parent draw for the counterfactual modes")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--n-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--seed", type=int, help="default: the VAE's training seed")
    p.add_argument("--dtype", choices=list(DTYPES), default="float64")
    p.add_argument("--max-per-file", type=int, default=0, help=">0 optimizes only the first rows of each test file (quick checks)")
    p.add_argument("--write-every", type=int, default=2, help="write the PNGs after every this many batches")
    p.add_argument("--out-root", type=Path, help="folder for the output folders; default: the VAE run directory")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = DTYPES[args.dtype]
    # forked before any CUDA work so the workers start without a CUDA context
    pool = Pool(len(os.sched_getaffinity(0)))
    vae, heads, config = load_vae(args.vae_run_dir, args.vae_ckpt, args.cls_ckpt, device, dtype)
    seed = config["experiment_params"]["manual_seed"] if args.seed is None else args.seed
    print(f"device: {device}, dtype: {args.dtype}, seed: {seed}, VAE {args.vae_ckpt}, heads {args.cls_ckpt}", flush=True)
    for mode in args.modes:
        run_mode(mode, args, vae, heads, config, pool, device, dtype, seed)
    pool.close()
    pool.join()


if __name__ == "__main__":
    main()
