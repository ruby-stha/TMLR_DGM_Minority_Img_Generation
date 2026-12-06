"""Training CSV for augmentation efficacy on Co-occurrence MNIST: the real train_<split>.csv plus every image of one
generated folder, each labelled with the (d1, d2) the model was asked for. Use it as train_data_path in
configs/cooc_aug_eff.yaml; generated paths are written as absolute paths, which the dataset loader uses as they are.

Usage: python metrics/post_generation_check/build_aug_csv_cooc.py <train csv> <generated folder> <out csv> [--name gan_random]
"""

import argparse
import csv
from pathlib import Path

FIELDS = ["idx", "path", "group", "pair", "d1", "d2", "source"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("train_csv", type=Path)
    p.add_argument("gen_dir", type=Path, help="folder holding generated.csv")
    p.add_argument("out_csv", type=Path)
    p.add_argument("--name", default="generated", help="value of the source column for the generated rows")
    args = p.parse_args()

    with args.train_csv.open(newline="") as f:
        rows = [{k: r[k] for k in FIELDS[:-1]} | {"source": "real"} for r in csv.DictReader(f)]
    n_real = len(rows)
    gen_dir = args.gen_dir.resolve()
    with (gen_dir / "generated.csv").open(newline="") as f:
        gen = list(csv.DictReader(f))
    missing = [r["path"] for r in gen if not (gen_dir / r["path"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images listed in {gen_dir / 'generated.csv'} are missing, e.g. {missing[0]}")
    rows += [{"idx": f"gen{r['idx']}", "path": str(gen_dir / r["path"]), "group": r["group"], "pair": r["pair"],
              "d1": r["d1"], "d2": r["d2"], "source": args.name} for r in gen]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    n_maj = sum(r["group"] == "maj" for r in gen)
    print(f"{args.out_csv}: {n_real} real + {len(gen)} generated ({n_maj} majority) from {gen_dir}")


if __name__ == "__main__":
    main()
