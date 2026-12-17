"""Turns an experiment configuration into datasets, using the manifest, a locked split and the line caches."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from modivision.text.vocab import Vocabulary
from modivision.training.config import ExperimentConfig
from modivision.training.data import CropDataset, load_crops, load_synthetic

MANIFEST = "manifests/samples_v1.parquet"


def file_sha256(path: Path) -> str:
    """Hash of a file, or of all Parquet parts of a folder in name order."""
    digest = hashlib.sha256()
    for part in sorted(path.glob("*.parquet")) if path.is_dir() else [path]:
        with part.open("rb") as f:
            for block in iter(lambda f=f: f.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def load_split_ids(data_root: Path, split: str, part: str) -> list[str]:
    data = json.loads((data_root / "splits" / f"{split}.json").read_text(encoding="utf-8"))
    return data["assignments"][part]


def manifest_rows(data_root: Path) -> dict[str, dict]:
    table = pq.read_table(data_root / MANIFEST, columns=["sample_id", "raw_text", "quality_flags", "split_group_id"])
    return {row["sample_id"]: row for row in table.to_pylist()}


def texts_for(rows: dict[str, dict], ids: list[str], exclude_flags: list[str]) -> dict[str, str]:
    """Raw transcriptions of the requested samples, leaving out samples with an excluded quality flag."""
    banned = set(exclude_flags)
    return {i: rows[i]["raw_text"] for i in ids if not banned & set(rows[i]["quality_flags"] or [])}


def assemble(
    cfg: ExperimentConfig, data_root: Path, vocab: Vocabulary
) -> tuple[list[tuple[CropDataset, float]], CropDataset, dict]:
    """Training sources with weights, the validation set, and a provenance record of every input file."""
    rows = manifest_rows(data_root)
    train_ids = load_split_ids(data_root, cfg.data.split, "train")
    val_ids = load_split_ids(data_root, cfg.data.split, "val")
    height = cfg.data.line_height
    sources = []
    for source in cfg.data.sources:
        path = data_root / source.path
        if source.kind == "real":
            dataset = load_crops(path, texts_for(rows, train_ids, cfg.data.exclude_flags), height, vocab)
        elif source.kind == "synthmode":
            # A synthetic rendering follows the split of the real sample whose text it shows.
            numbers = {i.split("/")[1] for i in train_ids}
            ids = [i for i in rows if i.startswith("synthmode/") and i.split("/")[1] in numbers]
            dataset = load_crops(path, texts_for(rows, ids, []), height, vocab)
        else:
            dataset = load_synthetic(path, height, vocab, source.limit, source.fonts)
        if not len(dataset):
            raise ValueError(f"source {source.path} is empty")
        sources.append((dataset, source.weight))
    # Validation labels are never filtered by flags, so that every experiment is scored on the same crops.
    eval_set = load_crops(data_root / cfg.data.eval_lines, texts_for(rows, val_ids, []), height, vocab)
    files = {MANIFEST, f"splits/{cfg.data.split}.json", cfg.data.eval_lines, *(s.path for s in cfg.data.sources)}
    provenance = {
        "data_files_sha256": {name: file_sha256(data_root / name) for name in sorted(files)},
        "split_version": cfg.data.split,
        "vocab_version": vocab.version,
    }
    return sources, eval_set, provenance
