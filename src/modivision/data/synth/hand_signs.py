"""Signs drawn from our own strokes because the fonts have no glyph for them.

The control points are our own drawings in letter units (headline at y = 0, baseline at y = 1, y downwards). They were
made after looking at how the sign is written in the MoDeTrans crops; no image data is copied.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HandSign:
    """A few strokes, each given by control points that a smooth curve passes through."""

    strokes: tuple[tuple[tuple[float, float], ...], ...]
    advance: float

    def polylines(self, spacing: float = 0.05) -> list[np.ndarray]:
        return [catmull_rom(np.asarray(stroke, dtype=np.float64), spacing) for stroke in self.strokes]


def catmull_rom(control: np.ndarray, spacing: float) -> np.ndarray:
    """Smooth curve through the control points, sampled at roughly equal distances."""
    if len(control) < 3:
        n = max(2, int(np.hypot(*(control[-1] - control[0])) / spacing) + 1)
        return control[0] + np.linspace(0.0, 1.0, n)[:, None] * (control[-1] - control[0])
    padded = np.concatenate([2 * control[:1] - control[1:2], control, 2 * control[-1:] - control[-2:-1]])
    pieces = []
    for k in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[k - 1 : k + 3]
        n = max(2, int(np.hypot(*(p2 - p1)) / spacing) + 1)
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        pieces.append(
            0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2 + (3 * p1 - p0 - 3 * p2 + p3) * t**3)
        )
    return np.concatenate([*pieces, control[-1:]])


# The S-shaped sign after numbers in land and grain measures (MoDeTrans 1929-1931, 709, 1230, 1268). Transcribers typed
# it as a Greek sigma or as the digit 6. It resembles U+A837 NORTH INDIC PLACEHOLDER MARK, but that reading has not been
# confirmed by a Modi expert.
_MEASURE = HandSign(
    strokes=(((0.62, 0.10), (0.38, 0.16), (0.26, 0.36), (0.36, 0.55), (0.46, 0.74), (0.32, 0.98), (0.08, 1.02)),),
    advance=0.72,
)

HAND_SIGNS: dict[str, HandSign] = {"σ": _MEASURE, "6": _MEASURE}
