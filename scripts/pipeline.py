"""Run the first training series unattended: prepare data, render synthetic lines, train, summarise.

Made for a Kaggle notebook with two GPUs, but works with one GPU or none. Finished steps are skipped and interrupted
training resumes, so the script can simply be started again.

    python scripts/pipeline.py --runs /kaggle/working/runs
    python scripts/pipeline.py --runs /tmp/check --quick      # minutes-long functional check, not a result
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CORPUS_NAME = "mr.wiki-filt.train.text.shuf.txt.gz"
DAKSHINA = "https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar"
QUICK = ["optim.max_steps=4", "optim.warmup_steps=2", "schedule.eval_every=4", "schedule.log_every=2", "data.workers=0",
         "data.max_padded_width=4000", "data.curriculum_steps=0"]  # fmt: skip


def say(*text: object) -> None:
    print(time.strftime("[%H:%M:%S]"), *text, flush=True)


def run(*command: object, gpu: int | None = None, log: Path | None = None) -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    parts = [sys.executable, *map(str, command)]
    if log is None:
        subprocess.run(parts, check=True, cwd=ROOT, env=env)
    else:
        with log.open("a", encoding="utf-8") as out:
            subprocess.run(parts, check=True, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT)


def fetch_corpus() -> Path | None:
    """Marathi sentences from the Dakshina corpus. The 2 GB archive is streamed and not stored."""
    folder = DATA / "raw" / "corpora" / "dakshina_mr"
    found = list(folder.rglob(CORPUS_NAME))
    if not found and shutil.which("curl") and os.name == "posix":
        folder.mkdir(parents=True, exist_ok=True)
        member = f"*/mr/native_script_wikipedia/{CORPUS_NAME}"
        command = f"curl -sSL --fail {DAKSHINA} | tar -xf - -C '{folder}' --wildcards '{member}'"
        subprocess.run(["bash", "-o", "pipefail", "-c", command], check=True)
        found = list(folder.rglob(CORPUS_NAME))
    return found[0] if found else None


def prepare(quick: bool) -> None:
    run("scripts/download_public_hf.py")
    if not list((DATA / "raw" / "fonts").rglob("*.ttf")):
        run("scripts/download_fonts.py")
    if not (DATA / "manifests" / "samples_v1.parquet").exists():
        run("scripts/build_manifest.py")
    lines = DATA / "processed" / "lines-v1" / "lines.parquet"
    if not lines.exists():
        source = DATA / "raw" / "modetrans" / "train-00000-of-00001.parquet"
        run("scripts/build_line_cache.py", "--dataset", "modetrans", "--source", source, "--out", lines,
            "--workers", min(4, os.cpu_count() or 2))  # fmt: skip


def render(quick: bool) -> None:
    folder = DATA / "processed" / ("synth-quick" if quick else "synth-v1")
    corpus = None if quick else fetch_corpus()
    for seed in range(1 if quick else 5):
        out = folder / f"part-{seed}.parquet"
        if not out.exists():
            extra = ["--corpus", corpus] if corpus else []
            run("scripts/build_synth_cache.py", "--count", 60 if quick else 10_000, "--seed", seed, "--out", out,
                "--workers", min(4, os.cpu_count() or 2), *extra)  # fmt: skip


def train(name: str, runs: Path, gpu: int | None, quick: bool, *overrides: str) -> None:
    settings = [*overrides, *(QUICK if quick else [])]
    if quick and name == "p01_ctc_synth":
        settings.append("data.sources=[{kind: synthetic, path: processed/synth-quick}]")
    say("training", name, "on GPU", gpu)
    run("scripts/train.py", "--config", f"experiments/configs/{name}.yaml", "--data-root", DATA, "--runs", runs,
        *(["--set", *settings] if settings else []), gpu=gpu, log=runs / f"{name}.log")  # fmt: skip
    result = json.loads((runs / name / "result.json").read_text(encoding="utf-8"))
    say("finished", name, "validation CER", round(result["validation"]["cer"], 4))


def summary(runs: Path) -> None:
    say("SUMMARY (validation split; CER = character error rate, lower is better)")
    for path in sorted(runs.glob("*/result.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        v = r["validation"]
        print(f"{r['experiment_id']:32s} CER {v['cer']:.4f}  without spaces {v['cer_nospace']:.4f}  WER {v['wer']:.4f}  "
              f"best step {r['best_step']}  minutes {r['training_seconds'] / 60:.0f}")  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--restore", type=Path, help="folder to search for runs saved by an earlier session")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    import torch

    gpus = torch.cuda.device_count()
    say("GPUs:", [torch.cuda.get_device_name(i) for i in range(gpus)] or "none")
    if not gpus and not args.quick:
        say("No GPU is available. Switch the accelerator on and start again.")
        return 1
    runs = args.runs.resolve()
    runs.mkdir(parents=True, exist_ok=True)
    if args.restore and args.restore.is_dir():
        for saved in args.restore.rglob("last.pt"):
            target = runs / saved.parent.name
            if not target.exists():
                shutil.copytree(saved.parent, target)
                say("restored", saved.parent.name)
    prepare(args.quick)
    if not args.quick:
        # A few steps on the real GPU and data, so that a setup problem shows up in minutes.
        run("scripts/train.py", "--config", "experiments/configs/b01_ctc_real.yaml", "--data-root", DATA, "--runs",
            "/tmp/modivision-check", "--set", "experiment_id=check", "optim.max_steps=20", "schedule.eval_every=20",
            "schedule.log_every=10", gpu=0)  # fmt: skip

    failures: list[str] = []

    def series(*steps) -> None:
        for label, step in steps:
            try:
                step()
            except Exception as error:
                failures.append(label)
                say("FAILED", label, repr(error))
                return

    first, second = (0, 1 % gpus) if gpus else (None, None)
    baseline = ("b01", lambda: train("b01_ctc_real", runs, second, args.quick))
    main_line = [
        ("rendering", lambda: render(args.quick)),
        ("p01", lambda: train("p01_ctc_synth", runs, first, args.quick)),
        ("f01", lambda: train("f01_ctc_synth_then_real", runs, first, args.quick)),
    ]
    if gpus > 1:
        side = threading.Thread(target=series, args=(baseline,))
        side.start()
        series(*main_line)
        side.join()
    else:
        series(*main_line)
        series(baseline)
    summary(runs)
    if failures:
        say("failed steps:", failures, "- see the .log files")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
