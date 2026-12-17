"""Evaluate a trained checkpoint on one part of a split.

Example:
    python scripts/evaluate.py --checkpoint experiments/runs/b01/best.pt --part val --out experiments/reports/b01_val

The test part is locked: it needs --final, and every access is appended to <split>.test_access.jsonl.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from modivision.evaluation.metrics.text import cluster_bootstrap_ci, evaluate_texts
from modivision.text.normalize import normalize_target
from modivision.training.checkpointing.io import load_recognizer
from modivision.training.data import load_crops
from modivision.training.experiment import file_sha256, load_split_ids, manifest_rows, texts_for
from modivision.training.loops.trainer import predict
from modivision.training.tracking.registry import append_registry, utc_now


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--split", default="split-v1")
    parser.add_argument("--part", default="val", choices=["train", "val", "test"])
    parser.add_argument("--lines", default="processed/lines-v1/lines.parquet")
    parser.add_argument("--out", type=Path, required=True, help="output path without extension")
    parser.add_argument("--final", action="store_true", help="required for the locked test part")
    parser.add_argument("--device")
    args = parser.parse_args()

    if args.part == "test":
        if not args.final:
            parser.error("the test part is locked; pass --final only when model and decoding settings are final")
        append_registry(
            args.data_root / "splits" / f"{args.split}.test_access.jsonl",
            {"time": utc_now(), "checkpoint_sha256": file_sha256(args.checkpoint), "checkpoint": str(args.checkpoint)},
        )
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, vocab, metadata = load_recognizer(args.checkpoint, device)
    rows = manifest_rows(args.data_root)
    ids = load_split_ids(args.data_root, args.split, args.part)
    dataset = load_crops(args.data_root / args.lines, texts_for(rows, ids, []), model.cfg.line_height, vocab)
    missing = sorted(set(ids) - set(dataset.ids))
    predictions = predict(model, dataset, vocab, device)
    # A crop for which segmentation found no line counts as an empty prediction, not as a skipped sample.
    for i in missing:
        reference = normalize_target(rows[i]["raw_text"])
        predictions.append({"sample_id": i, "reference": reference, "ctc": "", "ctc_character_confidence": []})
    refs = [p["reference"] for p in predictions]
    groups = [rows[p["sample_id"]]["split_group_id"] for p in predictions]
    report = {
        "checkpoint": str(args.checkpoint),
        "experiment_id": metadata.get("experiment_id"),
        "split": args.split,
        "part": args.part,
        "groups": len(set(groups)),
        "crops_without_lines": missing,
        "results": {},
    }
    for output in [k for k in ("ctc", "attention") if k in predictions[0]]:
        hyps = [p.get(output, "") for p in predictions]
        report["results"][output] = evaluate_texts(refs, hyps).to_dict() | {
            f"{m}_ci95": cluster_bootstrap_ci(refs, hyps, groups, m) for m in ("cer", "cer_nospace", "wer")
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with args.out.with_suffix(".predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps(report["results"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
