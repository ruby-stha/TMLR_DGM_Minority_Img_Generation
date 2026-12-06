"""Correctness of CelebA generations: the share of images whose gender, hair colour and both are read as the
requested (gender, hair) by the two oracles. The paper reports "both".
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from celeba_utils import GROUPS, MAJORITY, generated_groups, load_generated, load_oracle, predict

METRICS = ["both", "gender", "hair"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gender_oracle", type=Path, required=True)
    p.add_argument("--hair_oracle", type=Path, required=True)
    p.add_argument("--gen_paths", "-dp", nargs="+", type=Path, required=True, help="folders of generated images")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oracles = {name: load_oracle(path, device) for name, path in (("gender", args.gender_oracle), ("hair", args.hair_oracle))}
    for name, (_, task) in oracles.items():
        if not task.startswith(name):
            raise ValueError(f"the {name} oracle is a {task!r} oracle")

    with ThreadPoolExecutor(16) as pool:
        for folder in args.gen_paths:
            groups = generated_groups(folder)
            files = [f for g in groups for f in groups[g]]
            targets = np.array([g for g in groups for _ in groups[g]])
            images = torch.from_numpy(np.stack(list(pool.map(load_generated, files)))).permute(0, 3, 1, 2)
            hit = {"gender": predict(oracles["gender"][0], images) == targets[:, 0],
                   "hair": predict(oracles["hair"][0], images) == targets[:, 1]}
            hit["both"] = hit["gender"] & hit["hair"]

            def row(name: str, mask: np.ndarray) -> dict:
                return {"group": name, "n": int(mask.sum()), **{m: float(hit[m][mask].mean()) for m in METRICS}}

            is_group = {g: (targets == g).all(1) for g in groups}
            rows = [row(GROUPS[g], mask) for g, mask in is_group.items()]
            majority = np.isin(targets[:, 0] * 2 + targets[:, 1], [f * 2 + h for f, h in MAJORITY])
            rows += [row(name, mask) for name, mask in (("majority", majority), ("minority", ~majority)) if mask.any()]
            with (folder / "correctness.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["group", "n", *METRICS])
                writer.writeheader()
                writer.writerows(rows)
            print(f"Path: {folder}")
            for r in rows:
                print(f"  {r['group']:<13} n={r['n']:>5}  " + "  ".join(f"{m}={r[m]:.4f}" for m in METRICS))
            print("=================================================", flush=True)


if __name__ == "__main__":
    main()
