"""Makes recogniser confidence honest: measures calibration and fits a monotone correction on validation data.

A raw network posterior of 0.9 does not mean "right nine times out of ten". The product may only show a probability
after it went through :class:`Calibrator`, fitted on validation crops that were not used for training.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from modivision.evaluation.metrics.text import align


def character_correctness(ref: str, hyp: str) -> list[bool]:
    """For each predicted character, whether the optimal alignment matches it to an equal reference character."""
    return [op.op == "equal" for op in align(ref, hyp) if op.hyp is not None]


def expected_calibration_error(confidence: Sequence[float], correct: Sequence[bool], bins: int = 15) -> float:
    """Average gap between confidence and accuracy over bins holding equally many characters."""
    c, y = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    if not len(c):
        return float("nan")
    parts = [p for p in np.array_split(np.argsort(c, kind="stable"), bins) if len(p)]
    return float(sum(len(p) * abs(c[p].mean() - y[p].mean()) for p in parts) / len(c))


def reliability_table(confidence: Sequence[float], correct: Sequence[bool], bins: int = 10) -> list[dict]:
    """Accuracy per confidence band of equal width, for a reliability diagram."""
    c, y = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    band = np.minimum((c * bins).astype(int), bins - 1)
    return [
        {
            "from": b / bins,
            "to": (b + 1) / bins,
            "characters": int((band == b).sum()),
            "mean_confidence": float(c[band == b].mean()),
            "accuracy": float(y[band == b].mean()),
        }
        for b in range(bins)
        if (band == b).any()
    ]


@dataclass(frozen=True)
class Calibrator:
    """Monotone step-free mapping from raw confidence to estimated probability of being correct."""

    raw: list[float]
    calibrated: list[float]

    @staticmethod
    def fit(confidence: Sequence[float], correct: Sequence[bool], min_bin: int = 50) -> Calibrator:
        """Isotonic regression (pool adjacent violators) on bins of at least ``min_bin`` characters."""
        c, y = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
        if len(c) < 2 * min_bin:
            raise ValueError(f"need at least {2 * min_bin} characters to calibrate, got {len(c)}")
        order = np.argsort(c, kind="stable")
        blocks: list[list[float]] = []  # weight, sum of x, sum of y
        for part in np.array_split(order, len(c) // min_bin):
            blocks.append([float(len(part)), float(c[part].sum()), float(y[part].sum())])
            while len(blocks) > 1 and blocks[-2][2] / blocks[-2][0] >= blocks[-1][2] / blocks[-1][0]:
                last = blocks.pop()
                blocks[-1] = [a + b for a, b in zip(blocks[-1], last, strict=True)]
        return Calibrator([b[1] / b[0] for b in blocks], [b[2] / b[0] for b in blocks])

    def __call__(self, confidence: float) -> float:
        return float(np.interp(confidence, self.raw, self.calibrated))

    def to_dict(self) -> dict:
        return {"raw": self.raw, "calibrated": self.calibrated}
