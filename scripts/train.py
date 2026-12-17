"""Train one experiment.

Example:
    python scripts/train.py --config experiments/configs/b01_ctc_real.yaml --data-root data --runs experiments/runs

Re-running the same command resumes from the last checkpoint in the run directory.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from modivision.text.vocab import Vocabulary
from modivision.training.config import load_config
from modivision.training.experiment import assemble
from modivision.training.loops.trainer import Trainer
from modivision.training.tracking.registry import append_registry


def parse_overrides(pairs: list[str]) -> dict:
    overrides: dict = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        node = overrides
        *parents, leaf = key.split(".")
        for name in parents:
            node = node.setdefault(name, {})
        node[leaf] = yaml.safe_load(value)
    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("experiments/runs"))
    parser.add_argument("--registry", type=Path, help="default: <runs>/registry.jsonl")
    parser.add_argument("--device", help="cuda or cpu; default: cuda when available")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="for example optim.max_steps=200")
    args = parser.parse_args()

    cfg = load_config(args.config, parse_overrides(args.set))
    run_dir = args.runs / cfg.experiment_id
    if (run_dir / "result.json").exists():
        print(f"{cfg.experiment_id} already finished: {run_dir / 'result.json'}")
        return 0
    vocab = Vocabulary()
    sources, eval_set, provenance = assemble(cfg, args.data_root, vocab)
    provenance["command"] = " ".join(["python", *sys.argv])
    trainer = Trainer(cfg, vocab, sources, eval_set, run_dir, args.runs, provenance, args.device)
    record = trainer.fit()
    append_registry(args.registry or args.runs / "registry.jsonl", record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
