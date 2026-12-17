"""Find crops that show the same physical writing and save the evidence for every candidate pair.

Example:
    python scripts/audit_duplicates.py --source data/raw/modetrans/train-00000-of-00001.parquet \
        --lines data/processed/lines-v1/lines.parquet --out data/reports/duplicate_pairs_v1.csv
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from modivision.data.adapters.parquet_images import iter_modetrans
from modivision.data.deduplication.copies import compare_both, text_candidates
from modivision.data.line_cache import load_line_cache

_lines: dict = {}


def _load(path: str) -> None:
    _lines.update(load_line_cache(path))


def _compare(pair: tuple[str, str]):
    return compare_both(_lines.get(pair[0], []), _lines.get(pair[1], []))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--lines", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    candidates = text_candidates({s.sample_id: s.raw_text for s in iter_modetrans(args.source)})
    pairs = list(candidates)
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=_load, initargs=(str(args.lines),)) as pool:
        for pair, m in zip(pairs, pool.map(_compare, pairs, chunksize=32), strict=True):
            rows.append((*pair, round(candidates[pair], 3), round(m.best, 3), round(m.second, 3), m.matched, m.patches))
            if len(rows) % 1000 == 0:
                print(f"{len(rows)}/{len(pairs)}", flush=True)
    columns = ["id_a", "id_b", "text_containment", "best", "second", "matched", "patches"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).sort_values("second", ascending=False).to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
