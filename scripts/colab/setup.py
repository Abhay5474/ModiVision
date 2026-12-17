"""Prepare a fresh Colab runtime: packages, public data, fonts, manifest, line cache, saved runs, autosave.

Safe to run again: finished steps are skipped. Mount Google Drive first to restore and save runs.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
DRIVE = Path("/content/drive/MyDrive/ModiVision")
RUNS = Path("/content/runs")
CORPUS_NAME = "mr.wiki-filt.train.text.shuf.txt.gz"
DAKSHINA = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"


def run(*command: object) -> None:
    print("$", *command, flush=True)
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run([str(c) for c in command], check=True, cwd=ROOT, env=env)


def restore(name: str, target: Path) -> None:
    source = DRIVE / name
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.part"))
        print("restored", name, "from Drive")


def main() -> int:
    RUNS.mkdir(exist_ok=True)
    run(sys.executable, "-m", "pip", "install", "-q", "uharfbuzz", "freetype-py", "rapidfuzz")
    run(sys.executable, "scripts/download_public_hf.py")
    if not list((DATA / "raw" / "fonts").rglob("*.ttf")):
        run(sys.executable, "scripts/download_fonts.py")
    if not list((DATA / "raw" / "corpora").rglob(CORPUS_NAME)):
        folder = DATA / "raw" / "corpora" / "dakshina_mr"
        folder.mkdir(parents=True, exist_ok=True)
        # The archive is streamed; only the Marathi sentences are stored.
        member = f"*/mr/native_script_wikipedia/{CORPUS_NAME}"
        fetch = f"curl -sSL --fail {DAKSHINA} | tar -xf - -C '{folder}' --wildcards '{member}'"
        subprocess.run(["bash", "-o", "pipefail", "-c", fetch], check=True)
    if os.path.ismount("/content/drive"):
        if not any(RUNS.iterdir()):
            restore("runs", RUNS)
        if not (DATA / "processed" / "lines-v1" / "lines.parquet").exists():
            restore("processed", DATA / "processed")
        if subprocess.run(["pgrep", "-f", "colab/autosave.py"], capture_output=True).returncode:
            log = open("/content/autosave.log", "a")
            command = [sys.executable, ROOT / "scripts/colab/autosave.py"]
            subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
    else:
        print("WARNING: Google Drive is not mounted, nothing will be saved permanently")
    if not (DATA / "manifests" / "samples_v1.parquet").exists():
        run(sys.executable, "scripts/build_manifest.py")
    lines = DATA / "processed" / "lines-v1" / "lines.parquet"
    if not lines.exists():
        source = DATA / "raw" / "modetrans" / "train-00000-of-00001.parquet"
        run(sys.executable, "scripts/build_line_cache.py", "--dataset", "modetrans", "--source", source, "--out", lines)
    print("READY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
