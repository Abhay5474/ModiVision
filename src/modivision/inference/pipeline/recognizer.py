"""Image to Devanagari text with a trained checkpoint.

The raw reading always comes from the recogniser alone. When a language model is supplied, its reading is returned next to
the raw one and never replaces it, together with the places where the two differ.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from modivision.evaluation.error_analysis.categories import mark_differences
from modivision.inference.confidence.calibration import Calibrator
from modivision.inference.decoding.ctc import beam_search, greedy_decode
from modivision.models.language.ngram import NGramLM
from modivision.models.sequence.recognizer import HORIZONTAL_STRIDE, Recognizer
from modivision.text.vocab import Vocabulary
from modivision.training.checkpointing.io import load_recognizer
from modivision.training.data import pad_lines, scaled_width
from modivision.vision.segmentation.lines import SegmentationConfig, TextLine, segment_lines


@dataclass(frozen=True)
class CharacterReading:
    text: str
    confidence: float | None  # calibrated probability of being correct; None without a calibrator
    raw_confidence: float  # network posterior, not a probability of being correct
    x: int  # approximate horizontal position in the original image


@dataclass(frozen=True)
class LineReading:
    index: int
    bbox: tuple[int, int, int, int]
    polygon: list[tuple[int, int]]
    text: str
    characters: list[CharacterReading]
    confidence: float | None  # mean of the calibrated character confidences
    corrected_text: str | None = None
    corrections: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class Reading:
    width: int
    height: int
    lines: list[LineReading]
    text: str  # lines joined in reading order, raw recogniser output
    corrected_text: str | None
    model: dict  # what produced this reading

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LanguageSettings:
    """Beam-search weights, chosen on validation data."""

    weight: float = 0.5
    insertion_bonus: float = 1.0
    beam_width: int = 25


def resize_line(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] == height:
        return image
    size = (scaled_width(image.shape[1], image.shape[0], height), height)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


class ModiRecognizer:
    def __init__(
        self,
        model: Recognizer,
        vocab: Vocabulary,
        metadata: dict | None = None,
        language_model: NGramLM | None = None,
        language: LanguageSettings | None = None,
        calibrator: Calibrator | None = None,
        segmentation: SegmentationConfig | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model, self.vocab = model.eval(), vocab
        self.metadata = metadata or {}
        self.language_model = language_model
        self.language = language or LanguageSettings()
        self.calibrator = calibrator
        self.segmentation = segmentation or SegmentationConfig()
        self.batch_size = batch_size
        self.device = next(model.parameters()).device

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu", **options) -> ModiRecognizer:
        model, vocab, metadata = load_recognizer(path, device)
        return cls(model, vocab, metadata, **options)

    @torch.no_grad()
    def line_log_probs(self, images: Sequence[np.ndarray]) -> list[np.ndarray]:
        """CTC log-probabilities ``[T, C]`` for each line image, in input order."""
        height = self.model.cfg.line_height
        scaled = [resize_line(image, height) for image in images]
        out: list[np.ndarray | None] = [None] * len(scaled)
        order = sorted(range(len(scaled)), key=lambda i: scaled[i].shape[1])
        for start in range(0, len(order), self.batch_size):
            chosen = order[start : start + self.batch_size]
            batch, widths = pad_lines([scaled[i] for i in chosen])
            ink = 1.0 - batch.to(self.device).float() / 255.0
            result = self.model(ink, widths.to(self.device))
            values = result.log_probs.cpu().numpy()
            for k, i in enumerate(chosen):
                out[i] = values[k, : int(result.lengths[k])]
        return out

    def recognize(self, gray: np.ndarray, correct: bool = False) -> Reading:
        """Find the text lines of a grayscale image and read them."""
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("expected a two-dimensional uint8 grayscale image")
        if correct and self.language_model is None:
            raise ValueError("no language model is loaded")
        lines = segment_lines(gray, self.segmentation)
        log_probs = self.line_log_probs([line.image for line in lines]) if lines else []
        readings = [self._read_line(line, lp, correct) for line, lp in zip(lines, log_probs, strict=True)]
        return Reading(
            width=gray.shape[1],
            height=gray.shape[0],
            lines=readings,
            text=join_text([r.text for r in readings]),
            corrected_text=join_text([r.corrected_text or "" for r in readings]) if correct else None,
            model={
                "experiment_id": self.metadata.get("experiment_id"),
                "code_sha256": self.metadata.get("code_sha256"),
                "segmentation": self.segmentation.version,
                "language_correction": correct,
                "confidence_calibrated": self.calibrator is not None,
            },
        )

    def _read_line(self, line: TextLine, log_probs: np.ndarray, correct: bool) -> LineReading:
        decoded = greedy_decode(log_probs)
        x0, _, x1, _ = line.bbox
        # Line images are scaled copies of the box, so a time step maps back to the page by proportion.
        steps = max(1, log_probs.shape[0] * HORIZONTAL_STRIDE)
        characters = [
            CharacterReading(
                text=self.vocab.decode([symbol]),
                confidence=self.calibrator(p) if self.calibrator else None,
                raw_confidence=p,
                x=int(x0 + (frame + 0.5) * HORIZONTAL_STRIDE / steps * (x1 - x0)),
            )
            for symbol, p, frame in zip(decoded.ids, decoded.confidence, decoded.frames, strict=True)
        ]
        characters = _trim_spaces(characters)
        text = "".join(c.text for c in characters)
        corrected, corrections = None, []
        if correct:
            ids, _ = beam_search(
                log_probs,
                self.language.beam_width,
                self.language_model,
                self.language.weight,
                self.language.insertion_bonus,
            )[0]
            corrected = " ".join(self.vocab.decode(ids).split())
            corrections = [s for s in mark_differences(text, corrected) if s["op"] != "equal"]
        return LineReading(
            index=line.index,
            bbox=line.bbox,
            polygon=line.polygon,
            text=text,
            characters=characters,
            confidence=float(np.mean([c.confidence for c in characters])) if self.calibrator and characters else None,
            corrected_text=corrected,
            corrections=corrections,
        )


def _trim_spaces(characters: list[CharacterReading]) -> list[CharacterReading]:
    """Drop leading, trailing and repeated spaces while keeping text and confidences aligned."""
    kept: list[CharacterReading] = []
    for c in characters:
        if c.text != " " or (kept and kept[-1].text != " "):
            kept.append(c)
    return kept[:-1] if kept and kept[-1].text == " " else kept


def join_text(lines: Sequence[str]) -> str:
    """Join line texts into a passage.

    Modi lines break anywhere, also inside words, and the writing gives no sign of it. The lines are therefore joined
    with a line break, which keeps the layout visible and does not pretend to know whether a word continues.
    """
    return "\n".join(lines)
