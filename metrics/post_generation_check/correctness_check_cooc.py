"""Correctness of Co-occurrence MNIST generations: the share of images whose left digit, right digit and both digits 
are read as the requested (d1, d2) by the dataset's per-cell oracle. The majority value is over test_maj, the minority
value the mean and standard deviation over the test_min_subset files in the folder. The paper reports "both".
Results go to <folder>/correctness.csv.
"""

import argparse
import csv
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cooc_utils import generated_groups, load_classifier, predict_cells

METRICS = ["both", "left", "right"]


def _read_png(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def correctness(classifier, rows: list[dict], pool: ThreadPoolExecutor) -> dict[str, float]:
    images = torch.from_numpy(np.stack(list(pool.map(_read_png, [r["path"] for r in rows])))).unsqueeze(1).float() / 255
    cond = torch.tensor([[int(r["d1"]), int(r["d2"])] for r in rows])
    hit = predict_cells(classifier, images) == cond
    return {"both": hit.all(1).float().mean().item(), "left": hit[:, 0].float().mean().item(),
            "right": hit[:, 1].float().mean().item()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", type=Path, required=True, help="dataset root holding cell_classifier.pt")
    p.add_argument("--gen_paths", "-dp", nargs="+", type=Path, required=True, help="folders holding generated.csv")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = load_classifier(args.data_root / "cell_classifier.pt", device)
    with ThreadPoolExecutor(16) as pool:
        for folder in args.gen_paths:
            rows = [{"group": name, "n": len(group_rows), **correctness(classifier, group_rows, pool)}
                    for name, group_rows in generated_groups(folder).items()]
            subsets = [r for r in rows if r["group"] != "maj"]
            if len(subsets) > 1:
                rows += [{"group": f"min_{label}", "n": subsets[0]["n"], **{m: stat([r[m] for r in subsets]) for m in METRICS}}
                         for label, stat in (("mean", statistics.mean), ("std", statistics.stdev))]
            with (folder / "correctness.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["group", "n", *METRICS])
                writer.writeheader()
                writer.writerows(rows)
            print(f"Path: {folder}")
            for r in rows:
                print(f"  {r['group']:<12} n={r['n']:>5}  " + "  ".join(f"{m}={r[m]:.4f}" for m in METRICS))
            print("=================================================", flush=True)


if __name__ == "__main__":
    main()
