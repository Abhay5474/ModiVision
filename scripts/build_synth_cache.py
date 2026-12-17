"""Render synthetic Modi lines to a Parquet cache. The same seed and inputs give the same lines.

Each rendered line goes through the same segmentation as the real crops, so both have the same size normalisation.

Example:
    python scripts/build_synth_cache.py --count 50000 --out data/processed/synth-v1/lines.parquet \
        --corpus data/raw/corpora/mr.txt.gz --data-root data --split split-v1
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from modivision.data.synth.corpora import TextSampler, read_sentences
from modivision.data.synth.render import LineSynthesizer
from modivision.text.normalize import normalize_target
from modivision.text.vocab import Vocabulary
from modivision.training.experiment import load_split_ids, manifest_rows
from modivision.vision.segmentation.lines import segment_lines

SCHEMA = pa.schema(
    [("text", pa.string()), ("font_name", pa.string()), ("width", pa.int32()), ("height", pa.int32()), ("png", pa.binary())]
)
_state: dict = {}


def _start(fonts: list[Path], corpora: list[list[str]], weights: list[float]) -> None:
    cv2.setNumThreads(1)
    _state["sampler"] = TextSampler(corpora, weights)
    _state["fonts"] = {f.stem: LineSynthesizer([f]) for f in fonts}


def _render(job: tuple[int, int]) -> dict | None:
    rng = np.random.default_rng(job)
    text = _state["sampler"].sample(rng)
    name = sorted(_state["fonts"])[int(rng.integers(len(_state["fonts"])))]
    image = _state["fonts"][name].render(text, rng)
    lines = segment_lines(np.pad(image, ((24, 24), (12, 12)), constant_values=255))
    if len(lines) != 1:
        return None
    line = lines[0].image
    if line.shape[1] < 12 * len(text):  # too narrow to hold its text: the normalisation went wrong
        return None
    png = cv2.imencode(".png", line)[1].tobytes()
    return {"text": text, "font_name": name, "width": line.shape[1], "height": line.shape[0], "png": png}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fonts", type=Path, default=Path("data/raw/fonts"))
    parser.add_argument("--corpus", type=Path, help="general Marathi text, one sentence per line")
    parser.add_argument("--corpus-limit", type=int, default=100_000)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--split", default="split-v1", help="only transcriptions of its train part are used")
    parser.add_argument("--transcript-share", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    rows = manifest_rows(args.data_root)
    corpora = [[normalize_target(rows[i]["raw_text"]) for i in load_split_ids(args.data_root, args.split, "train")]]
    weights = [1.0]
    if args.corpus:
        corpora.append(list(read_sentences(args.corpus, Vocabulary(), args.corpus_limit)))
        weights = [args.transcript_share, 1 - args.transcript_share]
    fonts = sorted(args.fonts.rglob("*.ttf"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    kept, started, buffer = 0, time.time(), []
    with ProcessPoolExecutor(args.workers, initializer=_start, initargs=(fonts, corpora, weights)) as pool:
        with pq.ParquetWriter(temporary, SCHEMA) as writer:
            jobs = ((args.seed, i) for i in range(args.count))
            for i, row in enumerate(pool.map(_render, jobs, chunksize=50), start=1):
                if row:
                    buffer.append(row)
                    kept += 1
                if len(buffer) >= 1000 or (i == args.count and buffer):
                    writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                    buffer = []
                if i % 2000 == 0:
                    print(f"{i}/{args.count} rendered, {kept} kept, {i / (time.time() - started):.0f}/s", flush=True)
    temporary.replace(args.out)
    summary = {"requested": args.count, "kept": kept, "seed": args.seed, "fonts": [f.stem for f in fonts],
               "split": args.split, "transcript_share": weights[0], "texts": [len(c) for c in corpora]}  # fmt: skip
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
