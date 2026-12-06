"""FID of Co-occurrence MNIST generations against the test split, per group at N = 2,500:
  majority: test_maj.csv vs the generated majority images
  minority subset k: test_min_subset<k>.csv  vs the generated images of subset k
The minority FID is the mean and standard deviation over the subsets, so both groups are compared at the 
same N. The real statistics are cached in --cache_dir. Results go to <folder>/fid.csv.
"""

import argparse
import csv
import os
import statistics
from pathlib import Path

import numpy as np
import torch
from pytorch_fid import fid_score
from pytorch_fid.inception import InceptionV3

from cooc_utils import TEST_FILES, generated_groups, real_paths

DIMS = 2048
N_GROUP = 2500


def statistics_of(files: list[str], model, device, batch_size: int, workers: int) -> tuple[np.ndarray, np.ndarray]:
    return fid_score.calculate_activation_statistics(files, model, batch_size, DIMS, device, workers)


def real_statistics(data_root: Path, cache: Path, model, device, batch_size: int, workers: int) -> dict:
    if cache.exists():
        cached = np.load(cache)
        return {name: (cached[f"{name}_mu"], cached[f"{name}_sigma"]) for name in TEST_FILES}
    stats = {name: statistics_of(real_paths(data_root, file), model, device, batch_size, workers)
             for name, file in TEST_FILES.items()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
    np.savez(tmp, **{f"{name}_{k}": v for name, (mu, sigma) in stats.items() for k, v in (("mu", mu), ("sigma", sigma))})
    os.replace(tmp, cache)  # atomic, in case several jobs build the cache at once
    print(f"cached real statistics in {cache}", flush=True)
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", type=Path, required=True)
    p.add_argument("--gen_paths", "-dp", nargs="+", type=Path, required=True, help="folders holding generated.csv")
    p.add_argument("--cache_dir", type=Path, default=Path("logs/metrics_cache"))
    p.add_argument("--batch_size", type=int, default=250)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[DIMS]]).to(device).eval()
    real = real_statistics(args.data_root, args.cache_dir / "fid_real_stats_cooc_test.npz", model, device,
                           args.batch_size, args.workers)

    for folder in args.gen_paths:
        groups = {name: [r["path"] for r in rows] for name, rows in generated_groups(folder).items()}
        sizes = {name: len(files) for name, files in groups.items()}
        if any(n != N_GROUP for n in sizes.values()) or "maj" not in sizes or len(sizes) < 3:
            print(f"skip {folder}: group sizes {sizes}; needs {N_GROUP} per group, test_maj and at least two subsets")
            continue
        rows = [{"group": name, "n": len(files),
                 "fid": fid_score.calculate_frechet_distance(*real[name], *statistics_of(files, model, device, args.batch_size, args.workers))}
                for name, files in groups.items()]
        subset_fids = [r["fid"] for r in rows if r["group"] != "maj"]
        rows += [{"group": "min_mean", "n": N_GROUP, "fid": statistics.mean(subset_fids)},
                 {"group": "min_std", "n": N_GROUP, "fid": statistics.stdev(subset_fids)}]
        with (folder / "fid.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["group", "n", "fid"])
            writer.writeheader()
            writer.writerows(rows)
        fid = {r["group"]: r["fid"] for r in rows}
        print(f"{folder}: majority FID {fid['maj']:.2f} | minority FID {fid['min_mean']:.2f} ± {fid['min_std']:.2f}", flush=True)


if __name__ == "__main__":
    main()
