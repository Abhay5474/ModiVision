"""Download MoDeTrans and SynthMoDe at their pinned revisions and verify them.

Example: python scripts/download_public_hf.py --raw-root data/raw --receipts data/manifests
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from modivision.data.acquisition.hf import PUBLIC_DATASETS, IntegrityError, fetch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"), help="folder that holds one folder per dataset")
    parser.add_argument("--receipts", type=Path, default=Path("data/manifests"), help="folder for the JSON receipts")
    parser.add_argument("--only", choices=[d.name for d in PUBLIC_DATASETS], help="fetch a single dataset")
    args = parser.parse_args()
    failed = False
    for remote in PUBLIC_DATASETS:
        if args.only and remote.name != args.only:
            continue
        try:
            receipt = fetch(remote, args.raw_root, args.receipts)
        except IntegrityError as error:
            print(f"ERROR {remote.name}: {error}", file=sys.stderr)
            failed = True
        else:
            print(f"{receipt.dataset_name}: {receipt.size_bytes} bytes, sha256 {receipt.sha256}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
