"""Decide which traced headlines carry a line of text."""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from modivision.vision.segmentation.config import SegmentationConfig
from modivision.vision.segmentation.headlines import Headline, rectified_band


@dataclass(frozen=True)
class Row:
    """One row of writing."""

    curve: np.ndarray  # headline height for every image column
    x0: int  # extent over which the headline was seen
    x1: int
    score: float
    half: int  # half of the headline's thickness, with a small margin
    complete: bool = True  # False for a line that the image border cuts off; it takes its ink but yields no line image


def headline_half_thickness(ink: np.ndarray, line: Headline) -> int:
    """Distance from the curve to just outside the headline stroke."""
    profile = rectified_band(ink, line.curve, line.x0, line.x1, 0, 48, step=3).mean(axis=1)
    peak = profile[:5].max()
    below = np.flatnonzero(profile < 0.75 * peak)
    return int(np.clip(below[0] if len(below) else 3, 3, 36)) + 4


def hanging_strokes(ink: np.ndarray, line: Headline, half: int, letters: float) -> tuple[int, float]:
    """Count the strokes that hang from a headline and sum their widths.

    A stroke counts when it starts right below the headline and reaches almost half a letter height down. Text always has
    several. Ruled lines and the long flourishes that letters throw out have none or one.
    """
    depth = max(half + 4, int(0.8 * letters))
    band = rectified_band(ink, line.curve, line.x0, line.x1, half, depth)
    if band.size == 0:
        return 0, 0.0
    _, _, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    top = stats[1:, cv2.CC_STAT_TOP]
    reach = top + stats[1:, cv2.CC_STAT_HEIGHT]
    hanging = (top <= 2) & (reach >= 0.45 * letters - half)
    return int(hanging.sum()), float(stats[1:, cv2.CC_STAT_WIDTH][hanging].sum())


def _level_difference(a: Row | Headline, b: Row | Headline) -> float:
    """How far b lies below a, measured where both were seen, or in the gap between them."""
    x0, x1 = max(a.x0, b.x0), min(a.x1, b.x1)
    if x1 <= x0:
        x0, x1 = x1, x0 + 1
    return float(np.mean(b.curve[x0:x1] - a.curve[x0:x1]))


def _overlap(a: Row | Headline, b: Row | Headline) -> int:
    return max(0, min(a.x1, b.x1) - max(a.x0, b.x0))


def _join(a: Row, b: Row) -> Row:
    """Merge two pieces of the same headline; the stronger piece wins where both exist."""
    weak, strong = sorted((a, b), key=lambda r: r.score)
    x = np.arange(len(a.curve))
    near_weak = (x >= weak.x0) & (x < weak.x1) & ~((x >= strong.x0) & (x < strong.x1))
    curve = np.where(near_weak, weak.curve, strong.curve)
    left, right = sorted((weak, strong), key=lambda r: r.x0)
    if right.x0 > left.x1:
        gap = slice(left.x1 - 1, right.x0 + 1)
        curve[gap] = np.linspace(left.curve[left.x1 - 1], right.curve[right.x0], right.x0 - left.x1 + 2)
    outer = weak.x1 > strong.x1
    if outer:
        curve[weak.x1 :] = weak.curve[weak.x1 :]
    if weak.x0 < strong.x0:
        curve[: weak.x0] = weak.curve[: weak.x0]
    return Row(curve.astype(np.float32), min(a.x0, b.x0), max(a.x1, b.x1), a.score + b.score, max(a.half, b.half))


def select_rows(
    ink: np.ndarray, headlines: list[Headline], letters: float, config: SegmentationConfig
) -> tuple[list[Row], list[Headline]]:
    """Keep the headlines that carry text, ordered from top to bottom. Also returns the rejected ones."""
    rows: list[Row] = []
    rejected: list[Headline] = []
    height = ink.shape[0]
    for line in sorted(headlines, key=lambda h: -h.score):
        half = headline_half_thickness(ink, line)
        strokes, stroke_span = hanging_strokes(ink, line, half, letters)
        enough = strokes >= config.min_hanging_strokes or (strokes == 2 and stroke_span >= 1.5 * letters)
        if line.score < config.clear_headline_score:
            enough = enough and stroke_span >= config.min_stroke_share * (line.x1 - line.x0)
        crowded = False
        for row in rows:
            apart = _level_difference(row, line) / letters
            if _overlap(row, line) > 0.25 * (line.x1 - line.x0) and -config.min_pitch < apart < config.min_pitch:
                crowded = True
        depth = (height - float(np.mean(line.curve[line.x0 : line.x1]))) / letters
        at_bottom = depth < config.min_visible_depth and line.score >= config.min_headline_score * 1.5
        if not crowded and (enough or at_bottom):
            rows.append(Row(line.curve, line.x0, line.x1, line.score, half, complete=not at_bottom))
        else:
            rejected.append(line)

    merged = True
    while merged:
        merged = False
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                beside = _overlap(a, b) <= 0.25 * min(a.x1 - a.x0, b.x1 - b.x0)
                if beside and abs(_level_difference(a, b)) < config.same_row_tolerance * letters:
                    joined = replace(_join(a, b), complete=a.complete or b.complete)
                    rows = [r for k, r in enumerate(rows) if k not in (i, j)] + [joined]
                    merged = True
                    break
            if merged:
                break
    rows.sort(key=lambda r: float(r.curve.mean()))
    return rows, rejected
