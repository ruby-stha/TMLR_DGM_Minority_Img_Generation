"""PRDC of Co-occurrence MNIST generations against the test split, with the same grouping as fid_check_cooc.py
"""

import argparse
import csv
import os
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

from cooc_utils import TEST_FILES, generated_groups, real_paths

METRICS = ["precision", "recall", "density", "coverage"]
N_GROUP = 2500


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_vgg(seed: int, device: str) -> nn.Module:
    seed_everything(seed)  # the weights are drawn on the CPU, so they depend only on the seed
    vgg = models.vgg16(weights=None)
    vgg.classifier = nn.Sequential(*list(vgg.classifier.children())[:-3])
    return vgg.to(device).eval()


def fingerprint(model: nn.Module) -> np.ndarray:
    return np.array([p.detach().double().abs().sum().item() for p in model.parameters()])


@torch.no_grad()
def compute_prdc(real_features: np.ndarray, fake_features: np.ndarray, nearest_k: int, device: str) -> dict[str, float]:
    """prdc.compute_prdc with the distances computed by torch (float64), which is much faster on the GPU."""
    real = torch.as_tensor(real_features, dtype=torch.float64, device=device)
    fake = torch.as_tensor(fake_features, dtype=torch.float64, device=device)
    # radius of the k-th nearest neighbour: the (k+1)-th smallest distance, the smallest being the point itself
    real_radii = torch.cdist(real, real).kthvalue(nearest_k + 1, dim=1).values
    fake_radii = torch.cdist(fake, fake).kthvalue(nearest_k + 1, dim=1).values
    d = torch.cdist(real, fake)
    inside_real = d < real_radii[:, None]
    return {"precision": inside_real.any(dim=0).double().mean().item(),
            "recall": (d < fake_radii[None, :]).any(dim=1).double().mean().item(),
            "density": (inside_real.sum(dim=0).double().mean() / nearest_k).item(),
            "coverage": (d.min(dim=1).values < real_radii).double().mean().item()}


def _load(path: str) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("L"), dtype=np.float32) / 255


@torch.no_grad()
def embed(model: nn.Module, paths: list[str], size: tuple[int, int], device: str, batch_size: int) -> np.ndarray:
    feats = []
    for i in range(0, len(paths), batch_size):
        x = torch.from_numpy(np.stack([_load(p) for p in paths[i:i + batch_size]]))[:, None].to(device)
        x = F.interpolate(x, size=size, mode="bicubic", align_corners=False).clamp(0, 1)
        feats.append(model((x * 2 - 1).repeat(1, 3, 1, 1)).cpu().numpy())
    return np.concatenate(feats)


def real_features(data_root: Path, cache: Path, model, size, device, batch_size) -> dict[str, np.ndarray]:
    fp = fingerprint(model)
    if cache.exists():
        cached = np.load(cache)
        if np.allclose(cached["fingerprint"], fp, rtol=1e-6):
            return {name: cached[name] for name in TEST_FILES}
        sys.exit(f"{cache} was built with different VGG weights (another torch version?); delete it or use another seed")
    feats = {name: embed(model, real_paths(data_root, file), size, device, batch_size) for name, file in TEST_FILES.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, fingerprint=fp, **feats)
    os.replace(tmp, cache)  # atomic, in case several jobs build the cache at once
    print(f"cached real features in {cache}", flush=True)
    return feats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--gen_paths", "-dp", nargs="+", type=Path, required=True, help="folders holding generated.csv")
    p.add_argument("--cache_dir", type=Path, default=Path("logs/metrics_cache"))
    p.add_argument("--nearest_k", type=int, default=5)
    p.add_argument("--vgg_seed", type=int, default=1225, help="seed of the random VGG16 weights, as in prdc_check.py")
    p.add_argument("--size", type=int, nargs=2, default=(224, 448), help="height and width the images are resized to")
    p.add_argument("--batch_size", type=int, default=125)
    args = p.parse_args()
    size = tuple(args.size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_vgg(args.vgg_seed, device)
    cache = args.cache_dir / f"prdc_real_feats_cooc_test_randvgg_seed{args.vgg_seed}_{size[0]}x{size[1]}.npz"
    real = real_features(args.data_root, cache, model, size, device, args.batch_size)

    for folder in args.gen_paths:
        groups = {name: [r["path"] for r in rows] for name, rows in generated_groups(folder).items()}
        sizes = {name: len(files) for name, files in groups.items()}
        if any(n != N_GROUP for n in sizes.values()) or "maj" not in sizes or len(sizes) < 3:
            print(f"skip {folder}: group sizes {sizes}; needs {N_GROUP} per group, test_maj and at least two subsets")
            continue
        rows = [{"group": name, "n": N_GROUP,
                 **compute_prdc(real[name], embed(model, files, size, device, args.batch_size), args.nearest_k, device)}
                for name, files in groups.items()]
        subsets = [r for r in rows if r["group"] != "maj"]
        rows += [{"group": f"min_{label}", "n": N_GROUP, **{m: stat([r[m] for r in subsets]) for m in METRICS}}
                 for label, stat in (("mean", statistics.mean), ("std", statistics.stdev))]
        with (folder / "prdc.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["group", "n", *METRICS])
            writer.writeheader()
            writer.writerows(rows)
        r = {x["group"]: x for x in rows}
        print(f"{folder}\n  majority " + " ".join(f"{m} {r['maj'][m]:.3f}" for m in METRICS)
              + "\n  minority " + " ".join(f"{m} {r['min_mean'][m]:.3f}±{r['min_std'][m]:.3f}" for m in METRICS), flush=True)


if __name__ == "__main__":
    main()
