"""Precision, recall, density and coverage (Naeem et al. 2020) of CelebA generations against the real test split,
per (gender, hair) subgroup and for majority and minority pooled. The paper reports density and coverage.

Coverage and density depend on the size of the reference set, so every subgroup uses the same number of real and
generated images: --n_per_group (180, the size of the smallest real test subgroup, male|blond), both drawn at random
again in each of --repeats repeats; the pooled rows use that many per subgroup.
"""

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from celeba_utils import GROUPS, MAJORITY, MINORITY, generated_groups, load_generated, load_real, real_test_groups

METRICS = ["precision", "recall", "density", "coverage"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


@torch.no_grad()
def embed(model: nn.Module, paths: list[str], loader, device: str, batch_size: int = 128) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    feats = []
    for i in range(0, len(paths), batch_size):
        x = torch.from_numpy(np.stack([loader(p) for p in paths[i:i + batch_size]])).permute(0, 3, 1, 2).to(device)
        x = F.interpolate((x + 1) / 2, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        feats.append(model((x - mean) / std).cpu().numpy())
    return np.concatenate(feats)


def evaluate(real: dict, gen: dict, n: int, repeats: int, k: int, seed: int, device: str) -> list[dict]:
    rng = np.random.RandomState(seed)

    def pick(feats: np.ndarray) -> np.ndarray:
        return feats[rng.choice(len(feats), n, replace=False)]

    def row(name: str, groups: list[tuple[int, int]]) -> dict:
        runs = [compute_prdc(np.concatenate([pick(real[g]) for g in groups]),
                             np.concatenate([pick(gen[g]) for g in groups]), k, device) for _ in range(repeats)]
        out = {"group": name, "n": n * len(groups)}
        for m in METRICS:
            out[f"{m}_mean"] = float(np.mean([r[m] for r in runs]))
            out[f"{m}_std"] = float(np.std([r[m] for r in runs]))
        return out

    rows = [row(name, [g]) for g, name in GROUPS.items() if g in gen]
    rows += [row(name, groups) for name, groups in (("majority", MAJORITY), ("minority", MINORITY))
             if all(g in gen for g in groups)]
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", type=Path, required=True, help="folder holding img_align_celeba/")
    p.add_argument("--gen_paths", "-dp", nargs="+", type=Path, required=True, help="folders of generated images")
    p.add_argument("--n_per_group", type=int, default=180)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--nearest_k", type=int, default=5)
    p.add_argument("--seed", type=int, default=1225)
    args = p.parse_args()

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    vgg.classifier = nn.Sequential(*list(vgg.classifier.children())[:-3])  # up to fc2 and its ReLU
    vgg = vgg.to(device).eval()

    real_paths = real_test_groups(args.data_dir)
    print("real test images per group:", {GROUPS[g]: len(v) for g, v in real_paths.items()})
    rng = random.Random(args.seed)
    for g in real_paths:
        rng.shuffle(real_paths[g])
    real = {g: embed(vgg, real_paths[g], load_real, device) for g in GROUPS}

    for folder in args.gen_paths:
        gen_paths = generated_groups(folder)
        print(f"{folder}: generated images per group", {GROUPS[g]: len(v) for g, v in gen_paths.items()})
        gen = {g: embed(vgg, v, load_generated, device) for g, v in gen_paths.items()}
        n = min([args.n_per_group] + [len(f) for f in real.values()] + [len(f) for f in gen.values()])
        rows = evaluate(real, gen, n, args.repeats, args.nearest_k, args.seed, device)
        with (folder / "prdc.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for r in rows:
            print(f"  {r['group']:<13} n={r['n']:>4}  "
                  + "  ".join(f"{m} {r[f'{m}_mean']:.3f}±{r[f'{m}_std']:.3f}" for m in METRICS), flush=True)


if __name__ == "__main__":
    main()
