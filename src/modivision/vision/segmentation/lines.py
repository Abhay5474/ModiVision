"""Text line segmentation: from a crop or page region to one straightened, size-normalised image per line.

Steps: clean the image, trace headlines, decide which headlines carry text, give every stroke to its line, then cut each
line out. A line image is straightened along its headline, so the headline sits at a fixed row. Height and width are
normalised separately: the height by the measured letter height, the width by the spacing of upright strokes. MoDeTrans
crops were squeezed or stretched into one fixed size by the publisher, so a single scale factor would not be enough.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from modivision.vision.preprocessing.ops import preprocess, stroke_width
from modivision.vision.segmentation.assignment import assign_ink
from modivision.vision.segmentation.config import SegmentationConfig
from modivision.vision.segmentation.headlines import rectified_band, trace_headlines
from modivision.vision.segmentation.rows import Row, select_rows

__all__ = ["SegmentationConfig", "TextLine", "segment_lines"]


@dataclass(frozen=True)
class TextLine:
    index: int  # reading order, 0-based
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 in original image pixels, end-exclusive
    polygon: list[tuple[int, int]]  # outline in original image pixels
    image: np.ndarray  # uint8, height == config.line_height, ink of other lines removed
    clipped: float  # share of the line's ink that lies outside the fixed-height image


def segment_lines(gray: np.ndarray, config: SegmentationConfig | None = None) -> list[TextLine]:
    """Find the text lines of a uint8 grayscale image, in reading order."""
    config = config or SegmentationConfig()
    cleaned = preprocess(gray)
    ink = cleaned.ink
    if not ink.any():
        return []
    headlines, letters = trace_headlines(ink, config)
    if not headlines or letters is None:
        return []
    rows, _ = select_rows(ink, headlines, letters, config)
    if not rows:
        return []
    result = assign_ink(ink, rows, letters, stroke_width(ink), config)
    amount = np.bincount(np.maximum(result.owner, 0).ravel(), minlength=len(result.rows) + 1)[1:]
    traced = [a for a, row in zip(amount, result.rows, strict=True) if row.score > 0]
    typical = float(np.median(traced)) if traced else 0.0
    stretch = _width_correction(ink, result.rows, letters, config)
    lines: list[TextLine] = []
    for k, row in enumerate(result.rows):
        # Rows found without a headline may be a date or a signature, but also stains or printing that shows through.
        enough = row.score > 0 or amount[k] >= config.min_bare_share * typical
        if row.complete and enough:
            mask = result.owner == k + 1
            if np.count_nonzero(mask.any(axis=0)) >= letters:
                lines.append(_cut_out(len(lines), cleaned.gray, mask, row, letters, stretch, config))
    return lines


def stroke_pitch(ink: np.ndarray, rows: list[Row], letters: float) -> float | None:
    """Mean horizontal distance between upright strokes, measured through the middle of the letters of all rows.

    Only stretches with writing count: gaps wider than one and a half letter heights are left out.
    """
    distances: list[np.ndarray] = []
    for row in rows:
        if row.score <= 0:
            continue
        band = rectified_band(ink, row.curve, row.x0, row.x1, int(0.4 * letters), max(1, int(0.7 * letters)))
        for level in band[:: max(1, len(band) // 5)]:
            rises = np.flatnonzero(np.diff(level.astype(np.int8)) > 0)
            gaps = np.diff(rises)
            distances.append(gaps[gaps < 1.5 * letters])
    pooled = np.concatenate(distances) if distances else np.zeros(0)
    return float(pooled.mean()) if len(pooled) >= 20 else None


def _width_correction(ink: np.ndarray, rows: list[Row], letters: float, config: SegmentationConfig) -> float:
    """Extra horizontal scale, on top of the scale given by the letter height."""
    pitch = stroke_pitch(ink, rows, letters)
    if pitch is None:
        return 1.0
    wanted = config.stroke_pitch / config.letter_share  # in letter heights
    return float(np.clip(wanted * letters / pitch, config.min_stretch, config.max_stretch))


def _cut_out(
    index: int,
    gray: np.ndarray,
    mask: np.ndarray,
    row: Row,
    letters: float,
    stretch: float,
    config: SegmentationConfig,
) -> TextLine:
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    height = config.line_height
    scale = config.letter_share * height / letters
    above = config.headline_position * height / scale  # image rows kept above the headline, in original pixels
    below = height / scale - above

    # Keep soft edges next to the line's own strokes, but nothing that belongs to other lines.
    near = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    own = np.where(near, gray, 255).astype(np.float32)
    scale_x = scale * stretch
    width = max(8, round((x1 - x0) * scale_x))
    # Sample on a finer grid and average down, which avoids aliasing when large writing is shrunk.
    fine = max(1, int(np.ceil(1 / scale)))
    columns = (np.arange(width * fine) + 0.5) / (scale_x * fine) + x0 - 0.5
    offsets = (np.arange(height * fine) + 0.5) / (scale * fine) - above - 0.5
    curve = np.interp(columns, np.arange(len(row.curve)), row.curve)
    map_x = np.broadcast_to(columns.astype(np.float32), (len(offsets), len(columns))).copy()
    map_y = (offsets[:, None] + curve[None, :]).astype(np.float32)
    body = cv2.remap(own, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if fine > 1:
        body = cv2.resize(body, (width, height), interpolation=cv2.INTER_AREA)
    margin = config.side_margin
    image = np.pad(np.clip(np.rint(body), 0, 255).astype(np.uint8), ((0, 0), (margin, margin)), constant_values=255)

    depth = ys - row.curve[xs]
    clipped = float(np.mean((depth < -above) | (depth >= below)))
    return TextLine(index, (x0, y0, x1, y1), _outline(mask, x0, x1), image, clipped)


def _outline(mask: np.ndarray, x0: int, x1: int, pieces: int = 24) -> list[tuple[int, int]]:
    """Coarse polygon around the line's ink: upper edge left to right, then lower edge right to left."""
    edges = np.unique(np.linspace(x0, x1, pieces + 1).astype(int))
    upper, lower = [], []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        ys = np.flatnonzero(mask[:, a:b].any(axis=1))
        if len(ys):
            upper += [(int(a), int(ys[0])), (int(b), int(ys[0]))]
            lower += [(int(a), int(ys[-1]) + 1), (int(b), int(ys[-1]) + 1)]
    return upper + lower[::-1]
