"""Checkpoint files. Everything needed to serve a model is inside the file, and loading never executes pickled code."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from modivision.models.sequence.recognizer import Recognizer, RecognizerConfig
from modivision.text.normalize import NORMALIZATION_VERSION
from modivision.text.vocab import VOCAB_VERSION, Vocabulary

CHECKPOINT_FORMAT = 1


def atomic_save(data: dict, path: Path) -> None:
    """Write to a temporary file first, so an interrupted save cannot destroy the previous checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary)
    os.replace(temporary, path)


def model_payload(weights: dict, cfg: RecognizerConfig, vocab: Vocabulary, **metadata) -> dict:
    return {
        "format": CHECKPOINT_FORMAT,
        "weights": {k: v.detach().cpu() for k, v in weights.items()},
        "model_config": cfg.to_dict(),
        "vocab_version": vocab.version,
        "vocab_characters": vocab.characters,
        "normalization_version": NORMALIZATION_VERSION,
        **metadata,
    }


def load_recognizer(path: str | Path, device: str | torch.device = "cpu") -> tuple[Recognizer, Vocabulary, dict]:
    """Load a served model. Returns the model in evaluation mode, its vocabulary and the checkpoint metadata."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported checkpoint format {data.get('format')!r}")
    vocab = Vocabulary(data["vocab_characters"], data["vocab_version"])
    model = Recognizer(RecognizerConfig.from_dict(data["model_config"]))
    model.load_state_dict(data["weights"])
    metadata = {k: v for k, v in data.items() if k not in ("weights", "training_state")}
    return model.to(device).eval(), vocab, metadata


def load_initial_weights(model: Recognizer, path: str | Path, skip: list[str]) -> dict:
    """Copy matching weights from another checkpoint and report exactly what was and was not loaded."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["vocab_version"] != VOCAB_VERSION:
        raise ValueError("cannot initialise from a checkpoint with another vocabulary version")
    own = model.state_dict()
    usable = {
        k: v
        for k, v in data["weights"].items()
        if k in own and own[k].shape == v.shape and not any(k.startswith(p) for p in skip)
    }
    model.load_state_dict(usable, strict=False)
    return {
        "source": str(path),
        "source_experiment": data.get("experiment_id"),
        "loaded": len(usable),
        "not_initialised": sorted(set(own) - set(usable)),
    }
