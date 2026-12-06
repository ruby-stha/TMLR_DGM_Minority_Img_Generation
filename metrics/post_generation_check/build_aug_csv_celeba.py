"""Generated-image list for augmentation efficacy on CelebA: every generation of one generator run, labelled with
the (gender, hair) the generator was asked for. Pass it to diffusion_latent_opt/train_densenet_celeba.py --aug_csv; 
the real training split is added there.
"""

import argparse
import csv
from pathlib import Path

from celeba_utils import GROUPS, generated_groups


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_csv", type=Path)
    p.add_argument("gen_dirs", nargs="+", type=Path)
    p.add_argument("--per_group", type=int, default=3000, help="images expected per subgroup; 0 skips the check")
    args = p.parse_args()

    labels = {}
    for folder in args.gen_dirs:
        for g, files in generated_groups(folder.absolute()).items():
            labels |= {Path(f): g for f in files}
    counts = {name: sum(lbl == g for lbl in labels.values()) for g, name in GROUPS.items()}
    if args.per_group and any(n != args.per_group for n in counts.values()):
        raise SystemExit(f"expected {args.per_group} images per subgroup, found {counts}")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "female", "hair"])
        # sorted by path, the order of the paper runs (it decides the shuffled batches)
        writer.writerows((str(path), *labels[path]) for path in sorted(labels))
    print(f"{args.out_csv}: {sum(counts.values())} generated images {counts}")


if __name__ == "__main__":
    main()
