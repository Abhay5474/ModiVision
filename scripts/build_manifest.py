"""Build the sample manifest from the raw files and the locked split.

Example:
    python scripts/build_manifest.py --data-root data --split split-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from modivision.data.adapters.parquet_images import (
    MODETRANS_REVISION,
    PARQUET_NAME,
    SYNTHMODE_REVISION,
    decode_gray,
    iter_modetrans,
    iter_synthmode,
)
from modivision.data.schemas.sample import MANIFEST_VERSION, SampleRecord, flag_counts, validate_manifest
from modivision.data.splitting.split import load_split
from modivision.text.normalize import NORMALIZATION_VERSION, has_editorial_brackets, normalize_target, strip_spaces

REPOSITORY = "https://huggingface.co/datasets/historyHulk/"
DEVANAGARI_CROPS = {590, 591}  # by AI visual review
RESTRICTIONS = (
    "Dataset card says MIT, but 924 images come from MODI-HHDoc, whose terms are research use only and no "
    "redistribution. Treated as research use only, not redistributed."
)


def perceptual_hash(gray: np.ndarray) -> str:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].ravel()
    return f"{int(''.join('1' if v else '0' for v in low > np.median(low)), 2):016x}"


def flags_for(raw_text: str, number: int, real: bool) -> list[str]:
    flags = []
    if has_editorial_brackets(raw_text):
        flags.append("editorial_brackets")
    if len(strip_spaces(normalize_target(raw_text))) < 12:
        flags.append("very_short_text")
    if real and number in DEVANAGARI_CROPS:
        flags.append("non_modi_script")
    return flags


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--split", default="split-v1")
    args = parser.parse_args()
    split = load_split(args.data_root / "splits" / f"{args.split}.json")
    records = []
    for name, revision, reader, repository in (
        ("modetrans", MODETRANS_REVISION, iter_modetrans, "MoDeTrans"),
        ("synthmode", SYNTHMODE_REVISION, iter_synthmode, "SynthMoDe"),
    ):
        source = args.data_root / "raw" / name / PARQUET_NAME
        downloaded = datetime.fromtimestamp(source.stat().st_mtime, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        real = name == "modetrans"
        for s in reader(source):
            gray = decode_gray(s.image_bytes)
            column = "image" if real else s.sample_id.rsplit("/", 1)[1]
            parent = f"modetrans/{s.number}"
            script = "Deva" if real and s.number in DEVANAGARI_CROPS else "Modi"
            records.append(
                SampleRecord(
                    sample_id=s.sample_id,
                    dataset_name=name,
                    dataset_version=revision,
                    source_url=f"{REPOSITORY}{repository}",
                    downloaded_at=downloaded,
                    source_file=f"{name}/{PARQUET_NAME}",
                    source_row=s.row,
                    file_sha256=hashlib.sha256(s.image_bytes).hexdigest(),
                    perceptual_hash=perceptual_hash(gray),
                    width=gray.shape[1],
                    height=gray.shape[0],
                    document_id=None,
                    writer_id=None,
                    parent_sample_id=None if real else parent,
                    image_path=f"{name}/{PARQUET_NAME}#row={s.row}&column={column}",
                    annotation_path=None,
                    annotation_level="region",
                    raw_text=s.raw_text,
                    target_text=normalize_target(s.raw_text),
                    normalization_version=NORMALIZATION_VERSION,
                    script=script,
                    language="mr",
                    font_name=None if real else {"image1": "MarathiCursive", "image2": "Noto Sans Modi"}[column],
                    synthetic_or_real="real" if real else "synthetic",
                    licence="MIT (dataset card)",
                    usage_restrictions=RESTRICTIONS if real else "See the dataset card.",
                    split_group_id=split.group_of(parent),
                    quality_flags=flags_for(s.raw_text, s.number, real),
                    reviewer_status="ai_visual_review" if script == "Deva" else "unreviewed",
                )
            )
    records = validate_manifest(records)
    out = args.data_root / "manifests" / f"{MANIFEST_VERSION}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([r.model_dump() for r in records]), out)
    summary = {
        "manifest_version": MANIFEST_VERSION,
        "rows": len(records),
        "real": sum(r.synthetic_or_real == "real" for r in records),
        "characters_in_real_targets": sum(len(r.target_text) for r in records if r.synthetic_or_real == "real"),
        "flags_on_real_samples": flag_counts([r for r in records if r.synthetic_or_real == "real"]),
        "latin_letters_in_labels": sum(bool(re.search("[A-Za-z]", r.raw_text)) for r in records),
    }
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
