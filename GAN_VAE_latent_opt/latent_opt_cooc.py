"""This file contains the code to do latent optimizaton with GAN for Co-occurrence MNIST"""

import argparse
import csv
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from data.cooccurrence_1x2 import TEST_FILES
from models.dcgan_models import Generator
from models.mlp import MLP
from models.VAE.VAEModel.VAEMain import VAEMain

DTYPES = {"float32": torch.float32, "float64": torch.float64}


def read_run_config(run_dir: Path) -> dict:
    configs = list(run_dir.glob("*.yaml"))
    if len(configs) != 1:
        raise SystemExit(f"expected one config .yaml in {run_dir}, found {len(configs)}")
    return yaml.safe_load(configs[0].read_text())


def load_generator(run_dir: Path, ckpt: str, device: torch.device, dtype: torch.dtype) -> tuple[Generator, dict]:
    config = read_run_config(run_dir)
    data, model = config["dataset"], config["model"]
    if model["use_labels"]:
        raise SystemExit(f"{run_dir} is a conditional GAN; latent optimization uses the unconditional one")
    generator = Generator(model["hidden_dim"], out_channels=data["in_channels"], img_size=tuple(data["img_size"]))
    path = run_dir / "checkpoints" / ("g-last.pth" if ckpt == "last" else f"gen_{ckpt}.pth")
    generator.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    generator.to(device=device, dtype=dtype).eval().requires_grad_(False)
    return generator, config


def load_classifier(run_dir: Path, ckpt: str, device: torch.device, dtype: torch.dtype) -> tuple[torch.nn.Module, MLP]:
    params = read_run_config(run_dir)["vae_cls_params"]
    vae = VAEMain(**params)
    vae.load_state_dict(torch.load(run_dir / "checkpoints" / f"vae_chkpoint_{ckpt}.ckpt", map_location="cpu", weights_only=True))
    head = MLP(params["latent_dim"], params["n_classes"], noise_std=params.get("cls_noise_std", 0.1))
    head.load_state_dict(torch.load(run_dir / "checkpoints" / f"cls_chkpoint_{ckpt}.ckpt", map_location="cpu", weights_only=True))
    encoder = vae.encoder.to(device=device, dtype=dtype).eval().requires_grad_(False)
    return encoder, head.to(device=device, dtype=dtype).eval().requires_grad_(False)


def optimize_batch(
    generator: Generator,
    classifiers: list[tuple[torch.nn.Module, MLP]],
    targets: torch.Tensor,
    z_init: torch.Tensor,
    dz_init: torch.Tensor,
    lr: float,
    n_steps: int,
    keep: str = "best",
    dz_penalty: float = 0.0,
) -> dict[str, torch.Tensor]:
    criterion = torch.nn.CrossEntropyLoss(reduction="none")
    dz = dz_init.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([dz], lr=lr)
    n = len(targets)
    device = targets.device
    best_conf = torch.zeros(n, dtype=z_init.dtype, device=device)
    both_success = torch.zeros(n, dtype=torch.bool, device=device)
    cell_success = torch.zeros(n, 2, dtype=torch.bool, device=device)
    kept_dz_norm = torch.zeros(n, dtype=z_init.dtype, device=device)
    kept = None

    for _ in range(n_steps):
        optimizer.zero_grad()
        img = generator(z_init + dz)
        dz_norm = dz.detach().norm(dim=1)
        logits = [head(encoder(img)[0]) for encoder, head in classifiers]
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
            update = success & (conf >= best_conf if keep == "best" else ~both_success)
            if kept is None:
                kept = img.detach().clone()
            kept[update] = img.detach()[update]
            best_conf[update] = conf[update]
            kept_dz_norm[update] = dz_norm[update]
            both_success |= success
            cell_success |= hit
            last, last_dz_norm = img.detach(), dz_norm

    kept[~both_success] = last[~both_success]
    kept_dz_norm[~both_success] = last_dz_norm[~both_success]
    return {"images": kept, "both_success": both_success, "cell_success": cell_success, "confidence": best_conf,
            "dz_norm": kept_dz_norm}


def to_uint8(images: torch.Tensor) -> np.ndarray:
    """[-1, 1] -> 8-bit grayscale."""
    return ((images.float() + 1) * 127.5).round().clamp(0, 255).to(torch.uint8).squeeze(1).cpu().numpy()


def _write_png(task: tuple[str, np.ndarray]) -> None:
    path, pixels = task
    Image.fromarray(pixels, mode="L").save(path)


def write_pngs(tasks: list[tuple[str, np.ndarray]], pool: Pool) -> None:
    for folder in {Path(t[0]).parent for t in tasks}:
        folder.mkdir(parents=True, exist_ok=True)
    for _ in pool.imap_unordered(_write_png, tasks, chunksize=64):
        pass


def write_stats(path: Path, rows: list[dict], cell_success: dict[str, list[bool]]) -> None:
    is_maj = [r["group"] == "maj" for r in rows]
    lines = []
    for label, flags in (("both", [r["guide_success"] for r in rows]), ("lbl1", cell_success["lbl1"]), ("lbl2", cell_success["lbl2"])):
        majority = sum(f for f, m in zip(flags, is_maj) if m)
        minority = sum(f for f, m in zip(flags, is_maj) if not m)
        lines += [f"Majority {label} sucess count = {majority}", f"Minority {label} sucess count = {minority}", ""]
    lines += [f"Total images = {len(rows)} ({sum(is_maj)} majority, {len(rows) - sum(is_maj)} minority)"]
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("gan_run_dir", type=Path, help="train_dcgan.py run directory of an unconditional GAN")
    p.add_argument("--gan-ckpt", default="epoch100", help="epochN or last")
    p.add_argument("--lbl1-cls-dir", type=Path, required=True, help="train_cls.py run directory of the left-digit classifier")
    p.add_argument("--lbl2-cls-dir", type=Path, required=True, help="train_cls.py run directory of the right-digit classifier")
    p.add_argument("--cls-ckpt", default="best", help="best or last")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--n-steps", type=int, default=1000)
    p.add_argument("--keep", choices=["best", "first"], default="best",
                   help="keep the most confident successful step (as latent_opt.py) or the first one")
    p.add_argument("--dz-penalty", type=float, default=0.0, help="lambda of the lambda * ||dz||^2 term")
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--seed", type=int, help="default: the GAN's training seed")
    p.add_argument("--dtype", choices=list(DTYPES), default="float64")
    p.add_argument("--out-dir", type=Path, help="default: <gan_run_dir>/latent_opt_<gan_ckpt>")
    p.add_argument("--max-per-file", type=int, default=0, help=">0 optimizes only the first rows of each test file (quick checks)")
    p.add_argument("--write-every", type=int, default=2, help="write the PNGs after every this many batches")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = DTYPES[args.dtype]
    out_dir = args.out_dir or args.gan_run_dir / f"latent_opt_{args.gan_ckpt}"
    if (out_dir / "generated.csv").exists():
        raise SystemExit(f"{out_dir} already holds generated images; remove it or pass --out-dir")
    pool = Pool(len(os.sched_getaffinity(0)))

    generator, gan_config = load_generator(args.gan_run_dir, args.gan_ckpt, device, dtype)
    classifiers = [load_classifier(d, args.cls_ckpt, device, dtype) for d in (args.lbl1_cls_dir, args.lbl2_cls_dir)]
    seed = gan_config["train"]["seed"] if args.seed is None else args.seed
    hidden_dim = gan_config["model"]["hidden_dim"]
    data_root = Path(gan_config["dataset"]["data_root"])
    print(f"device: {device}, dtype: {args.dtype}, seed: {seed}", flush=True)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    rows, tasks = [], []
    n_batches = 0
    cell_success = {"lbl1": [], "lbl2": []}
    for file in TEST_FILES.values():
        with (data_root / "splits" / file).open(newline="") as f:
            test_rows = list(csv.DictReader(f))
        if args.max_per_file:
            test_rows = test_rows[:args.max_per_file]
        labels = torch.tensor([[int(r["d1"]), int(r["d2"])] for r in test_rows])
        for start in range(0, len(labels), args.batch_size):
            t0 = time.time()
            targets = labels[start:start + args.batch_size].to(device)
            z_init = torch.randn(len(targets), hidden_dim, generator=gen, dtype=dtype).to(device)
            dz_init = (torch.randn(len(targets), hidden_dim, generator=gen, dtype=dtype) * 0.01).to(device)
            out = optimize_batch(generator, classifiers, targets, z_init, dz_init, args.lr, args.n_steps,
                                 args.keep, args.dz_penalty)
            pixels = to_uint8(out["images"])
            for i, row in enumerate(test_rows[start:start + len(targets)]):
                rel = Path(row["group"], row["pair"], f"img_{int(row['idx']):06d}_{row['d1']}_{row['d2']}.png")
                tasks.append((str(out_dir / rel), pixels[i]))
                rows.append({"idx": row["idx"], "path": str(rel), "group": row["group"], "pair": row["pair"],
                             "d1": row["d1"], "d2": row["d2"], "subset": row["subset"],
                             "guide_success": int(out["both_success"][i]),
                             "guide_confidence": round(out["confidence"][i].item(), 6),
                             "dz_norm": round(out["dz_norm"][i].item(), 4)})
            cell_success["lbl1"] += out["cell_success"][:, 0].tolist()
            cell_success["lbl2"] += out["cell_success"][:, 1].tolist()
            print(f"{file}: {start + len(targets)}/{len(labels)} conditions, "
                  f"guide success {out['both_success'].float().mean().item():.3f}, {time.time() - t0:.0f}s", flush=True)
            n_batches += 1
            if n_batches % args.write_every == 0:
                write_pngs(tasks, pool)
                tasks = []

    write_pngs(tasks, pool)
    pool.close()
    pool.join()
    with (out_dir / "generated.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_stats(out_dir / "stat.txt", rows, cell_success)
    run_info = {k: str(v) for k, v in vars(args).items()} | {"seed": seed, "out_dir": str(out_dir)}
    (out_dir / "run_info.json").write_text(json.dumps(run_info, indent=2) + "\n")
    print(f"wrote {len(rows)} images and generated.csv to {out_dir}")


if __name__ == "__main__":
    main()
