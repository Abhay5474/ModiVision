"""Fetch the two Modi fonts used for synthetic lines, with their licences, and verify them.

Noto Sans Modi is under the SIL Open Font License. MarathiCursive allows use, copying and modification for any purpose.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path

NOTO = "https://raw.githubusercontent.com/google/fonts/{commit}/ofl/notosansmodi/{name}"
NOTO_COMMIT = "8b0a1d0f5983c89bc2b93f1b5fb55f9e252744b5"
CURSIVE = "https://github.com/MihailJP/MarathiCursive/releases/download/v2.1/MarathiCursive-2.1.tar.xz"
SHA256 = {
    "NotoSansModi-Regular.ttf": "df1b8c6736fde0e7d8838370b336e4b22f84b465c81c817a8eceaab5d41ff33f",
    "MarathiCursiveT.ttf": "dbf83d1d634c7dff22081ebbf263d4d3044f1afc7d9e4f7ea1066e183a8739d6",
}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def save(data: bytes, path: Path) -> None:
    expected = SHA256.get(path.name)
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path.name} does not have the expected checksum")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(path, len(data), "verified" if expected else "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw/fonts"))
    args = parser.parse_args()
    for name in ("NotoSansModi-Regular.ttf", "OFL.txt"):
        save(fetch(NOTO.format(commit=NOTO_COMMIT, name=name)), args.out / "notosansmodi" / name)
    with tarfile.open(fileobj=io.BytesIO(fetch(CURSIVE)), mode="r:xz") as archive:
        for member in archive:
            name = Path(member.name).name
            if member.isfile() and (name == "MarathiCursiveT.ttf" or name.lower().startswith("license")):
                save(archive.extractfile(member).read(), args.out / "marathicursive" / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
