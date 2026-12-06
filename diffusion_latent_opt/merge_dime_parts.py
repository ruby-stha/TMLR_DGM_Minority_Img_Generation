"""
Combine the outputs of a DiME run that was split into several jobs.

Usage:   python merge_dime_parts.py <final_dir> <part_dir> [<part_dir> ...]
Example: python merge_dime_parts.py out/dime_random_z out/dime_random_z_part0 out/dime_random_z_part1
"""
# Here's why:
# Long run can be split by target file: each job runs main_dime_cooc.py with one --groups value (maj, min_subset0, ...)
# and its own --out_dir. 

# maj is test_maj.csv (2500 majority test images); the 20k minority test images cut into 8 disjoint sets of 
# 2500 so they match the size of maj, creating 0-7 min_subsets. This allows the majority and minority FID to be 
# computed at the same sample size as FID depends on it.

# This script moves the images of all parts into <final_dir>, writes a single generated.csv and summary.json for 
# the whole run, and deletes the part folders.


import csv
import json
import shutil
import sys
from pathlib import Path

GROUP_ORDER = ["maj"] + [f"min_subset{k}" for k in range(8)]


def main() -> None:
    final, parts = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    if (final / "generated.csv").exists():
        raise SystemExit(f"{final} already holds a merged run")
    missing = [p for p in parts if not (p / "generated.csv").exists()]
    if missing:
        raise SystemExit(f"parts without generated.csv: {', '.join(map(str, missing))}")

    rows, summaries = [], []
    for part in parts:
        with (part / "generated.csv").open(newline="") as f:
            part_rows = list(csv.DictReader(f))
        for r in part_rows:
            src, dst = part / r["path"], final / r["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                raise SystemExit(f"{dst} already exists; parts overlap")
            src.rename(dst)
        rows += part_rows
        summaries.append(json.loads((part / "summary.json").read_text()))

    group = lambda r: "maj" if r["group"] == "maj" else f"min_subset{r['subset']}"
    rows.sort(key=lambda r: GROUP_ORDER.index(group(r)))
    with (final / "generated.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)

    n = [s["n_conditions"] for s in summaries]
    merged = {k: v for k, v in summaries[0].items() if k not in ("groups", "seed", "out_dir")} | {
        "out_dir": str(final), "parts": [str(p) for p in parts], "seeds": [s.get("seed") for s in summaries],
        "n_conditions": sum(n), "seconds": sum(s["seconds"] for s in summaries),
        "guide_success": sum(s["guide_success"] * k for s, k in zip(summaries, n)) / sum(n),
    }
    (final / "summary.json").write_text(json.dumps(merged, indent=2) + "\n")
    for part in parts:
        shutil.rmtree(part)
    print(f"merged {len(parts)} parts, {len(rows)} conditions, into {final}")


if __name__ == "__main__":
    main()
