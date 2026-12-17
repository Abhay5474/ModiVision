"""Cut every crop of a dataset into line images.

Example:
    python scripts/build_line_cache.py --dataset modetrans --source data/raw/modetrans/train-00000-of-00001.parquet \
        --out data/processed/lines-v1/lines.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modivision.data.adapters.parquet_images import iter_modetrans, iter_synthmode
from modivision.data.line_cache import write_line_cache


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["modetrans", "synthmode"], required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    reader = iter_modetrans if args.dataset == "modetrans" else iter_synthmode
    summary = write_line_cache(reader(args.source), args.out, args.workers)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
