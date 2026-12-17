"""Training loop for the recogniser: weakly supervised CTC over joined lines, with an optional attention decoder."""

from __future__ import annotations

import itertools
import json
import math
import random
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from modivision.evaluation.metrics.text import evaluate_texts
from modivision.inference.decoding.ctc import DecodedText, greedy_decode
from modivision.models.sequence.recognizer import (
    HORIZONTAL_STRIDE,
    Recognizer,
    RecognizerConfig,
    count_parameters,
    join_lines,
    line_positions,
)
from modivision.text.vocab import Vocabulary
from modivision.training.augment import augment
from modivision.training.checkpointing.io import atomic_save, load_initial_weights, model_payload
from modivision.training.config import ExperimentConfig
from modivision.training.data import CropBatch, CropDataset, PixelBudgetSampler, collate, feasible
from modivision.training.tracking.registry import RunLogger, code_fingerprint, environment, git_commit, utc_now


def to_ink(images: Tensor) -> Tensor:
    """uint8 images with white background to float ink maps (1 = ink)."""
    return 1.0 - images.float() / 255.0


def build_model(cfg: ExperimentConfig, vocab: Vocabulary) -> Recognizer:
    fields = {"line_height": cfg.data.line_height, **cfg.model, "vocab_size": vocab.ctc_size}
    if cfg.decoder is not None:
        layout = {"vocab_size": vocab.decoder_size, "bos": vocab.bos, "eos": vocab.eos, "pad": vocab.pad}
        fields["decoder"] = {**cfg.decoder, **layout}
    return Recognizer(RecognizerConfig.from_dict(fields))


def compute_losses(model: Recognizer, batch: CropBatch, ink: Tensor, widths: Tensor, vocab: Vocabulary, cfg) -> dict:
    """All training losses for one batch. ``cfg`` is the experiment's ``OptimConfig``."""
    out = model(ink, widths)
    target_lengths = batch.target_lengths
    n_chars = target_lengths.sum().clamp(min=1)

    def ctc(log_probs: Tensor) -> tuple[Tensor, Tensor]:
        joined, lengths = join_lines(log_probs, out.lengths, batch.lines_per_crop)
        per_crop = F.ctc_loss(
            joined.transpose(0, 1), batch.targets, lengths, target_lengths, reduction="none", zero_infinity=True
        )
        return per_crop.sum() / n_chars, (per_crop == 0).sum()

    losses: dict[str, Tensor] = {}
    losses["ctc"], losses["infeasible"] = ctc(out.log_probs)
    total = cfg.ctc_weight * losses["ctc"]
    if cfg.aux_ctc_weight and out.aux_log_probs is not None:
        losses["aux_ctc"], _ = ctc(out.aux_log_probs)
        total = total + cfg.aux_ctc_weight * losses["aux_ctc"]
    if model.decoder is not None and cfg.attention_weight:
        losses["attention"] = attention_loss(model, batch, out, vocab, cfg)
        total = total + cfg.attention_weight * losses["attention"]
    losses["total"] = total
    return losses


def prepare_decoder_memory(model: Recognizer, out, lines_per_crop: list[int]) -> tuple:
    memory, lengths = join_lines(out.features, out.lengths, lines_per_crop)
    step, line = line_positions(out.lengths, lines_per_crop)
    return model.decoder.prepare_memory(memory, lengths, step, line)


def attention_loss(model: Recognizer, batch: CropBatch, out, vocab: Vocabulary, cfg) -> Tensor:
    sequences = torch.split(batch.targets, batch.target_lengths.tolist())
    longest = int(batch.target_lengths.max()) + 1
    device = batch.targets.device
    inputs = torch.full((len(sequences), longest), vocab.pad, dtype=torch.long, device=device)
    labels = inputs.clone()
    for i, s in enumerate(sequences):
        inputs[i, 0] = vocab.bos
        inputs[i, 1 : len(s) + 1] = s
        labels[i, : len(s)] = s
        labels[i, len(s)] = vocab.eos
    if cfg.token_noise:
        noisy = (torch.rand(inputs.shape, device=device) < cfg.token_noise) & (inputs < vocab.bos)
        inputs = torch.where(noisy, torch.randint(1, vocab.ctc_size, inputs.shape, device=device), inputs)
    logits = model.decoder(inputs, prepare_decoder_memory(model, out, batch.lines_per_crop))
    return F.cross_entropy(
        logits.float().flatten(0, 1), labels.flatten(), ignore_index=vocab.pad, label_smoothing=cfg.label_smoothing
    )


def learning_rate(step: int, cfg) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    floor = cfg.final_lr_fraction
    return cfg.lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


def batch_to(batch: CropBatch, device: torch.device) -> CropBatch:
    for name in ("images", "widths", "targets", "target_lengths"):
        setattr(batch, name, getattr(batch, name).to(device, non_blocking=True))
    return batch


class Trainer:
    """Trains one experiment. ``run_dir`` receives logs, predictions and checkpoints; an existing run is resumed."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        vocab: Vocabulary,
        sources: list[tuple[CropDataset, float]],
        eval_set: CropDataset,
        run_dir: Path,
        artifact_root: Path,
        provenance: dict,
        device: str | None = None,
    ) -> None:
        self.cfg, self.vocab, self.eval_set, self.run_dir = cfg, vocab, eval_set, run_dir
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.amp = cfg.optim.amp and self.device.type == "cuda"
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.logger = RunLogger(run_dir)
        self.sources = []
        for dataset, weight in sources:
            fits = feasible(dataset, HORIZONTAL_STRIDE)
            if not fits.all():
                self.logger.log("dropped_infeasible", count=int((~fits).sum()), of=len(dataset))
                dataset = dataset.subset(lambda i, fits=fits: bool(fits[i]))
            self.sources.append((dataset, weight))
        self.model = build_model(cfg, vocab).to(self.device)
        if self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)
        self.optimizer = torch.optim.AdamW(_parameter_groups(self.model, cfg.optim.weight_decay), lr=cfg.optim.lr)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.step, self.best, self.best_step, self.seconds = 0, math.inf, 0, 0.0
        self.history: list[dict] = []
        self.provenance = {
            **provenance,
            "experiment_id": cfg.experiment_id,
            "experiment_config": cfg.model_dump(mode="json"),
            "parameters": count_parameters(self.model),
            "code_sha256": code_fingerprint(),
            "git_commit": git_commit(),
            "environment": environment(),
            "train_crops": [len(d) for d, _ in self.sources],
            "eval_crops": len(eval_set),
        }
        resume = run_dir / "last.pt"
        if resume.exists():
            self.ema = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self._resume(resume)
        else:
            if cfg.init_from:
                self.provenance["initialised_from"] = load_initial_weights(
                    self.model, artifact_root / cfg.init_from, cfg.init_skip
                )
            self.ema = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.provenance["started_at"] = utc_now()
        self.logger.log(
            "start", step=self.step, parameters=self.provenance["parameters"], device=str(self.device),
            crops=self.provenance["train_crops"], eval_crops=len(eval_set),
        )

    # ---------------------------------------------------------------- data

    def _batches(self) -> Iterator[CropBatch]:
        """Endless stream of batches. Each step draws its source at random according to the source weights."""
        cfg = self.cfg.data
        streams = [self._stream(d, seed=1000 * i + self.cfg.seed) for i, (d, _) in enumerate(self.sources)]
        weights = [w for _, w in self.sources]
        chooser = random.Random(f"{self.cfg.seed}-{self.step}")
        if self.step < cfg.curriculum_steps:
            short = [
                (d.subset(lambda i, d=d: len(d.targets[i]) <= cfg.curriculum_max_chars), w) for d, w in self.sources
            ]
            early = [self._stream(d, seed=77 + i) for i, (d, _) in enumerate(short)]
            while self.step < cfg.curriculum_steps:
                yield next(chooser.choices(early, weights)[0])
        while True:
            yield next(chooser.choices(streams, weights)[0])

    def _stream(self, dataset: CropDataset, seed: int) -> Iterator[CropBatch]:
        cfg = self.cfg.data
        # Mixing the start step into the seed keeps a resumed run from replaying the batches it already saw.
        sampler = PixelBudgetSampler(dataset, cfg.max_padded_width, cfg.max_crops, seed=seed + 7919 * self.step)
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=collate,
            num_workers=cfg.workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=cfg.workers > 0,
        )
        for epoch in itertools.count():
            sampler.set_epoch(epoch)
            yield from loader

    # ---------------------------------------------------------------- training

    def fit(self) -> dict:
        cfg = self.cfg
        sched, optim = cfg.schedule, cfg.optim
        last_save = last_log = time.monotonic()
        evals_since_best = 0
        sums: dict[str, float] = {}
        stopped_early = False
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for batch in self._batches():
            if self.step >= optim.max_steps:
                break
            losses, grad_norm = self._train_step(batch)
            self.step += 1
            for k, v in {**losses, "grad_norm": grad_norm, "lines": float(len(batch.widths))}.items():
                sums[k] = sums.get(k, 0.0) + v
            if not math.isfinite(losses["total"]):
                raise FloatingPointError(f"loss became {losses['total']} at step {self.step}")
            if self.step % sched.log_every == 0:
                now = time.monotonic()
                elapsed, last_log = now - last_log, now
                self.seconds += elapsed
                means = {k: v / sched.log_every for k, v in sums.items() if k not in ("lines", "infeasible")}
                self.logger.log(
                    "train", step=self.step, lr=learning_rate(self.step, optim), **means,
                    infeasible=int(sums["infeasible"]), lines_per_s=sums["lines"] / elapsed,
                )
                sums = {}
            if self.step % sched.eval_every == 0 or self.step == optim.max_steps:
                metrics = self.evaluate()
                self.history.append({"step": self.step, **metrics})
                improved = metrics[sched.select_metric] < self.best
                if improved:
                    self.best, self.best_step, evals_since_best = metrics[sched.select_metric], self.step, 0
                    self._save_best(metrics)
                else:
                    evals_since_best += 1
                self.logger.log("eval", step=self.step, best=self.best, improved=improved, **metrics)
                last_log = time.monotonic()
                if sched.patience_evals and evals_since_best >= sched.patience_evals:
                    stopped_early = True
                    break
            if time.monotonic() - last_save > sched.save_every_minutes * 60:
                self._save_last()
                last_save = time.monotonic()
        self._save_last()
        return self._finish(stopped_early)

    def _train_step(self, batch: CropBatch) -> tuple[dict[str, float], float]:
        optim = self.cfg.optim
        self.model.train()
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate(self.step, optim)
        batch = batch_to(batch, self.device)
        ink, widths = augment(to_ink(batch.images), batch.widths, self.cfg.augment)
        if self.device.type == "cuda":
            ink = ink.to(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            losses = compute_losses(self.model, batch, ink, widths, self.vocab, optim)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(losses["total"]).backward()
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), optim.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self._update_ema()
        values = {k: float(v.detach()) for k, v in losses.items()}
        # The loss scaler makes occasional overflowing steps normal; they are skipped, not applied.
        return values, float(norm) if torch.isfinite(norm) else 0.0

    @torch.no_grad()
    def _update_ema(self) -> None:
        decay = min(self.cfg.optim.ema_decay, (1 + self.step) / (10 + self.step))
        for name, value in self.model.state_dict().items():
            if value.dtype.is_floating_point:
                self.ema[name].lerp_(value, 1 - decay)
            else:
                self.ema[name].copy_(value)

    # ---------------------------------------------------------------- evaluation

    def evaluate(self) -> dict:
        """Greedy evaluation of the averaged weights on the evaluation split."""
        live = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(self.ema)
        started = time.monotonic()
        self.predictions = predict(self.model, self.eval_set, self.vocab, self.device, self.cfg.data.max_padded_width)
        self.model.load_state_dict(live)
        refs = [p["reference"] for p in self.predictions]
        metrics = evaluate_texts(refs, [p["ctc"] for p in self.predictions]).to_dict()
        if self.model.decoder is not None:
            attention = evaluate_texts(refs, [p["attention"] for p in self.predictions]).to_dict()
            metrics |= {f"attention_{k}": v for k, v in attention.items() if k != "n_samples"}
        metrics["eval_seconds"] = time.monotonic() - started
        return metrics

    # ---------------------------------------------------------------- persistence

    def _save_best(self, metrics: dict) -> None:
        payload = model_payload(
            self.ema, self.model.cfg, self.vocab, step=self.step, metrics=metrics, **_plain(self.provenance)
        )
        atomic_save(payload, self.run_dir / "best.pt")
        with (self.run_dir / "best_predictions.jsonl").open("w", encoding="utf-8") as f:
            for p in self.predictions:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    def _save_last(self) -> None:
        atomic_save(
            {
                "model": self.model.state_dict(),
                "ema": self.ema,
                "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict(),
                "step": self.step,
                "best": self.best,
                "best_step": self.best_step,
                "seconds": self.seconds,
                "history": self.history,
                "provenance": _plain(self.provenance),
            },
            self.run_dir / "last.pt",
        )

    def _resume(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state["provenance"]["experiment_config"] != self.cfg.model_dump(mode="json"):
            raise ValueError(f"{path} belongs to a different configuration; use a new experiment_id")
        self.model.load_state_dict(state["model"])
        self.ema = state["ema"]
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        for name in ("step", "best", "best_step", "seconds", "history"):
            setattr(self, name, state[name])
        resumed = [*state["provenance"].get("resumed_at", []), utc_now()]
        self.provenance = {**self.provenance, "started_at": state["provenance"]["started_at"], "resumed_at": resumed}
        if "initialised_from" in state["provenance"]:
            self.provenance["initialised_from"] = state["provenance"]["initialised_from"]

    def _finish(self, stopped_early: bool) -> dict:
        best = next((h for h in self.history if h["step"] == self.best_step), None)
        peak = torch.cuda.max_memory_allocated() / 2**30 if self.device.type == "cuda" else None
        record = {
            **_plain(self.provenance),
            "finished_at": utc_now(),
            "training_seconds": round(self.seconds, 1),
            "steps": self.step,
            "stopped_early": stopped_early,
            "best_step": self.best_step,
            "validation": best,
            "peak_gpu_memory_gib": peak,
            "checkpoint": str(self.run_dir / "best.pt"),
        }
        (self.run_dir / "result.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        self.logger.log("done", step=self.step, best=self.best, best_step=self.best_step, minutes=self.seconds / 60)
        return record


def _plain(data: dict) -> dict:
    """Round-trip through JSON so checkpoints contain only plain types."""
    return json.loads(json.dumps(data, ensure_ascii=False, default=str))


def _parameter_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay applies to matrices and kernels, not to biases and normalisation scales."""
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    rest = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}]


@torch.no_grad()
def predict(
    model: Recognizer, dataset: CropDataset, vocab: Vocabulary, device: torch.device, max_padded_width: int = 48_000
) -> list[dict]:
    """Greedy predictions for every crop, in dataset order."""
    model.eval()
    sampler = PixelBudgetSampler(dataset, max_padded_width, shuffle=False, window=len(dataset) or 1)
    results: dict[str, dict] = {}
    for indices in sampler:
        batch = batch_to(collate([dataset[i] for i in indices]), device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            out = model(to_ink(batch.images), batch.widths)
            joined, lengths = join_lines(out.log_probs, out.lengths, batch.lines_per_crop)
            attention = None
            if model.decoder is not None:
                limit = int(lengths.max()) + 1
                tokens, _ = model.decoder.generate(
                    prepare_decoder_memory(model, out, batch.lines_per_crop), len(batch.ids),
                    max_length=min(limit, model.decoder.cfg.max_length),
                )
                attention = [_until_eos(t, vocab) for t in tokens.tolist()]
        joined_np = joined.cpu().numpy()
        for k, sample_id in enumerate(batch.ids):
            text, confidence = decoded_text(greedy_decode(joined_np[k, : int(lengths[k])]), vocab)
            record = {
                "sample_id": sample_id,
                "reference": batch.texts[k],
                "ctc": text,
                "ctc_character_confidence": [round(c, 4) for c in confidence],
            }
            if attention is not None:
                record["attention"] = " ".join(attention[k].split())
            results[sample_id] = record
    return [results[s] for s in dataset.ids]


def decoded_text(decoded: DecodedText, vocab: Vocabulary) -> tuple[str, list[float]]:
    """Text and per-character confidence with leading, trailing and repeated spaces removed, as in the references."""
    text, confidence = "", []
    for symbol, c in zip(decoded.ids, decoded.confidence, strict=True):
        ch = vocab.decode([symbol])
        if ch != " " or (text and text[-1] != " "):
            text += ch
            confidence.append(c)
    return (text[:-1], confidence[:-1]) if text.endswith(" ") else (text, confidence)


def _until_eos(tokens: list[int], vocab: Vocabulary) -> str:
    return vocab.decode(tokens[: tokens.index(vocab.eos)] if vocab.eos in tokens else tokens)
