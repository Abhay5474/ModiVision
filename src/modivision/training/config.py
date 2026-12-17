"""Experiment configuration. Unknown keys are errors, so a typo in a YAML file cannot silently change an experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from modivision.training.augment import AugmentConfig


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceConfig(_Section):
    """One training data source. ``path`` is relative to the data root."""

    kind: Literal["real", "synthmode", "synthetic"]
    path: str
    weight: float = Field(1.0, gt=0)  # relative probability that a training step uses this source
    limit: int | None = None  # synthetic only
    fonts: list[str] | None = None  # synthetic only: keep these font names


class DataConfig(_Section):
    split: str = "split-v1"
    sources: list[SourceConfig]
    eval_lines: str = "processed/lines-v1/lines.parquet"
    line_height: int = 64
    max_padded_width: int = 48_000  # lines x widest line per batch, in pixels at line_height
    max_crops: int = 64
    workers: int = 2
    exclude_flags: list[str] = []  # drop training samples that carry one of these quality flags
    curriculum_steps: int = 0  # first steps use only short crops
    curriculum_max_chars: int = 70


class OptimConfig(_Section):
    lr: float = 1e-3
    weight_decay: float = 1e-2
    warmup_steps: int = 500
    max_steps: int = 10_000
    final_lr_fraction: float = 0.01
    grad_clip: float = 5.0
    ema_decay: float = 0.999
    aux_ctc_weight: float = 0.1
    ctc_weight: float = 1.0
    attention_weight: float = 0.0  # used only when the model has a decoder
    label_smoothing: float = 0.1
    token_noise: float = 0.1  # fraction of decoder inputs replaced by random characters
    amp: bool = True


class ScheduleConfig(_Section):
    log_every: int = 50
    eval_every: int = 500
    save_every_minutes: float = 10.0
    patience_evals: int | None = None
    select_metric: str = "cer"


class ExperimentConfig(_Section):
    experiment_id: str
    research_question: str
    hypothesis: str
    seed: int = 0
    data: DataConfig
    model: dict[str, Any] = {}  # RecognizerConfig fields except vocab_size
    decoder: dict[str, Any] | None = None  # DecoderConfig fields except the vocabulary layout
    optim: OptimConfig = OptimConfig()
    schedule: ScheduleConfig = ScheduleConfig()
    augment: AugmentConfig = AugmentConfig()
    init_from: str | None = None  # checkpoint to start from, relative to the artifact root
    init_skip: list[str] = []  # parameter name prefixes that are not loaded from init_from


def _merge(base: dict, changes: dict) -> dict:
    merged = dict(base)
    for key, value in changes.items():
        both_sections = isinstance(value, dict) and isinstance(merged.get(key), dict)
        merged[key] = _merge(merged[key], value) if both_sections else value
    return merged


def load_config(path: str | Path, overrides: dict | None = None) -> ExperimentConfig:
    """Read a YAML experiment. A ``base`` key names another YAML file, relative to this one, to inherit from."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = raw.pop("base", None)
    while base:
        parent_path = path.parent / base
        parent = yaml.safe_load(parent_path.read_text(encoding="utf-8"))
        base, path = parent.pop("base", None), parent_path
        raw = _merge(parent, raw)
    return ExperimentConfig.model_validate(_merge(raw, overrides or {}))
