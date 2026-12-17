"""Create the locked split, and a plain random split that only serves to measure leakage.

Example:
    python scripts/create_splits.py --duplicates data/reports/duplicate_pairs_v1.csv --out data/splits
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from modivision.data.splitting.split import PARTS, assignments_hash, grouped_split, load_split, reach

N = 2043
MANUSCRIPTS = [(83, 177), (391, 589)]  # two long manuscripts, each in one hand, by AI visual review
NOT_MODI = {590, 591}  # Devanagari writing, by AI visual review


COPY_THRESHOLD = 0.86  # unrelated writing stays below about 0.85, copies confirmed by eye score 0.896 or more


def confirmed(table: pd.DataFrame) -> pd.DataFrame:
    """Pairs whose ink matches. Letters that only share a formulaic greeting do not count as copies."""
    return table[table["best"] >= COPY_THRESHOLD]


def sample_ids(numbers) -> list[str]:
    return [f"modetrans/{n}" for n in numbers]


def write(path: Path, version: str, method: str, seed: int, parameters: dict, parts: dict, groups: dict) -> None:
    assignments = {p: sample_ids(parts[p]) for p in PARTS}
    data = {
        "split_version": version,
        "manifest_version": "samples_v1",
        "method": method,
        "seed": seed,
        "parameters": parameters,
        "assignments": assignments,
        "groups": groups,
        "assignments_sha256": assignments_hash(assignments),
    }
    path.write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    load_split(path)
    print(version, {p: len(parts[p]) for p in PARTS}, "groups", len(set(groups.values())))


def make_groups(copies: list[tuple[int, int]], run: int = 20) -> dict[str, str]:
    """Group label per crop: stretches of neighbouring numbers, joined where copies connect them."""
    links: dict[int, set[int]] = {}
    for a, b in copies:
        links.setdefault((a - 1) // run, set()).add((b - 1) // run)
        links.setdefault((b - 1) // run, set()).add((a - 1) // run)
    return {f"modetrans/{n}": f"g{min(reach((n - 1) // run, links)):04d}" for n in range(1, N + 1)}


def random_parts(seed: int) -> dict[str, list[int]]:
    order = np.random.default_rng(seed).permutation(np.arange(1, N + 1)).tolist()
    a, b = round(0.8 * N), round(0.9 * N)
    return {"train": sorted(order[:a]), "test": sorted(order[a:b]), "val": sorted(order[b:]), "excluded": []}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--duplicates", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()
    table = confirmed(pd.read_csv(args.duplicates))
    copies = [(int(a.split("/")[1]), int(b.split("/")[1])) for a, b in zip(table["id_a"], table["id_b"], strict=True)]
    args.out.mkdir(parents=True, exist_ok=True)

    parameters = {"block": 15, "blocks_per_part": 13, "guard": 3, "copy_guard": 1}
    parts = grouped_split(
        list(range(1, N + 1)), copies, train_only=MANUSCRIPTS, not_held_out=NOT_MODI, seed=args.seed, **parameters
    )
    # Each held-out block is its own group, which is what confidence intervals resample.
    groups = make_groups(copies)
    held = sorted(parts["val"] + parts["test"])
    label = 5000
    for previous, n in zip([-99, *held[:-1]], held, strict=True):
        label += n - previous > 6
        groups[f"modetrans/{n}"] = f"g{label:04d}"
    write(args.out / "split-v1.json", "split-v1", "contiguous blocks, copies and guards excluded", args.seed,
          parameters, parts, groups)  # fmt: skip

    partner: dict[int, set[int]] = {}
    for a, b in copies:
        partner.setdefault(a, set()).add(b)
        partner.setdefault(b, set()).add(a)
    shares = []
    for seed in range(20):
        r = random_parts(seed)
        train = set(r["train"])
        copied = np.mean([bool(partner.get(n, set()) & train) for n in r["test"]])
        near = np.mean([bool({n - 1, n + 1} & train) for n in r["test"]])
        shares.append((copied, near))
    copied, near = np.array(shares).T
    report = {
        "confirmed_copy_pairs": len(copies),
        "crops_with_a_copy": len(partner),
        "random_80_10_10_over_20_seeds": {
            "test_crops_with_copy_in_train": [float(copied.mean()), float(copied.min()), float(copied.max())],
            "test_crops_with_adjacent_crop_in_train": [float(near.mean()), float(near.min()), float(near.max())],
            "columns": ["mean", "min", "max"],
        },
    }
    write(args.out / "random-v1.json", "random-v1", "per-image random, for measuring leakage only", 0, {},
          random_parts(0), make_groups(copies))  # fmt: skip
    (args.out.parent / "reports" / "leakage_v1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
