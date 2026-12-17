"""Find the headlines of Modi writing and measure the letter height below them.

Every line of Modi writing hangs from a headline: a pen stroke that runs along the top of the letters, usually drawn
first and often longer than the text. It is the most regular feature on the page, so lines are found by tracing
headlines rather than by looking for empty rows, which barely exist where ascenders and descenders interlock.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from modivision.vision.segmentation.config import SegmentationConfig

ROW_STEP = 2  # pixels per row of the evidence map
COLUMN_STEP = 8  # pixels per column of the evidence map


@dataclass(frozen=True)
class Headline:
    """One traced headline."""

    curve: np.ndarray  # float32, vertical position for every image column, extrapolated beyond both ends
    x0: int  # first column where the headline was seen
    x1: int  # one past the last such column
    score: float  # summed evidence along the trace; about 1 per 16 pixels of clean headline


def headline_evidence(ink: np.ndarray, config: SegmentationConfig) -> np.ndarray:
    """How much each place looks like part of a headline, between about -0.5 and 1.

    The value is the ink coverage of a slightly tilted horizontal segment centred there, minus half the coverage just
    above it, maximised over tilts. A headline is covered almost completely and has little above it. A row through letter
    bodies is covered by a third to a half and has as much above it. One map row is two pixels, one map column is eight.
    """
    height, width = ink.shape
    bridged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    small = cv2.resize(bridged * 255, (max(1, width // 4), max(1, height // ROW_STEP)), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32) / 255
    rows, columns = small.shape
    span = (config.headline_window // 4) | 1
    gap = max(1, config.headline_clearance // ROW_STEP)
    best: np.ndarray | None = None
    for slope in np.linspace(-config.max_slope, config.max_slope, config.slope_steps):
        step = slope * 4 / ROW_STEP
        level = np.float32([[1, 0, 0], [-step, 1, step * columns / 2]])
        back = np.float32([[1, 0, 0], [step, 1, -step * columns / 2]])
        tilted = cv2.warpAffine(small, level, (columns, rows), flags=cv2.INTER_LINEAR, borderValue=0)
        cover = cv2.blur(tilted, (span, 1), borderType=cv2.BORDER_CONSTANT)
        contrast = cover.copy()
        contrast[gap:] -= 0.5 * cover[:-gap]
        contrast = cv2.warpAffine(contrast, back, (columns, rows), flags=cv2.INTER_LINEAR, borderValue=0)
        best = contrast if best is None else cv2.max(best, contrast)
    assert best is not None
    return best[:, ::2].copy()


class _TraceTable:
    """Best left-to-right trace ending at every place of an evidence map, free to start anywhere.

    Each column adds ``evidence - toll``, so a trace can cross a gap between words only if the headline beyond the gap is
    worth it. One table serves several headlines: after one has been taken, every trace that passed through the cleared
    zone is spoiled, and the best unspoiled one is still exact.
    """

    def __init__(self, evidence: np.ndarray, toll: float, bend: float) -> None:
        # Stored with map columns first, so that each step works on contiguous memory.
        gain = np.ascontiguousarray(evidence.T - toll, dtype=np.float32)
        columns, rows = gain.shape
        total = np.zeros((columns, rows), np.float32)
        total[0] = gain[0]
        for x in range(1, columns):
            before, now = total[x - 1], total[x]
            np.maximum(before, 0, out=now)
            np.maximum(now[1:], before[:-1] - bend, out=now[1:])
            np.maximum(now[:-1], before[1:] - bend, out=now[:-1])
            now += gain[x]
        self.total = total
        # Which predecessor each place came from: the same row, the row above, the row below, or none.
        offers = np.full((4, columns, rows), -np.inf, np.float32)
        offers[0, 1:] = total[:-1]
        offers[1, 1:, 1:] = total[:-1, :-1] - bend
        offers[2, 1:, :-1] = total[:-1, 1:] - bend
        offers[3] = 0
        # Ties go to starting afresh, which keeps empty stretches out of a trace.
        self.source = 3 - offers[::-1].argmax(axis=0)
        self.spoiled = np.zeros((columns, rows), bool)

    def best(self) -> tuple[float, int, np.ndarray]:
        """Score, first map column and map row per column of the best unspoiled trace."""
        usable = np.where(self.spoiled, -1.0, self.total)
        x, y = np.unravel_index(int(usable.argmax()), usable.shape)
        score = float(usable[x, y])
        path = [y]
        while self.source[x, y] != 3:
            y += (0, -1, 1)[self.source[x, y]]
            x -= 1
            path.append(y)
        return score, int(x), np.array(path[::-1], dtype=np.int64)

    def spoil(self, zone: np.ndarray) -> None:
        """Rule out every trace that passes through the zone, given with map rows first."""
        self.spoiled |= zone.T
        hit = np.flatnonzero(self.spoiled.any(axis=1))
        if len(hit) == 0:
            return
        level, above, below = (self.source == k for k in (0, 1, 2))
        for x in range(int(hit[0]) + 1, len(self.spoiled)):
            before, now = self.spoiled[x - 1], self.spoiled[x]
            now |= level[x] & before
            now[1:] |= above[x, 1:] & before[:-1]
            now[:-1] |= below[x, :-1] & before[1:]


def _smooth_curve(x: np.ndarray, y: np.ndarray, width: int, sigma: float, default_slope: float = 0.0) -> np.ndarray:
    """Full-width curve through the traced points: smoothed inside, continued as straight lines outside."""
    if len(x) == 1:
        return (y[0] + default_slope * (np.arange(width) - x[0])).astype(np.float32)
    reach = max(1, int(3 * sigma / COLUMN_STEP))
    kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) * COLUMN_STEP / sigma) ** 2)
    kernel /= kernel.sum()
    # Odd reflection keeps the ends in place instead of pulling them towards the middle.
    left = 2 * y[0] - y[1 : reach + 1][::-1] if len(y) > reach else np.full(reach, y[0], float)
    right = 2 * y[-1] - y[-reach - 1 : -1][::-1] if len(y) > reach else np.full(reach, y[-1], float)
    smooth = np.convolve(np.concatenate([left, y, right]), kernel, mode="valid")
    columns = np.arange(width)
    curve = np.interp(columns, x, smooth)
    tail = min(len(x), 25)
    for outside, part in ((columns < x[0], slice(0, tail)), (columns > x[-1], slice(-tail, None))):
        if not outside.any():
            continue
        slope = np.polyfit(x[part], smooth[part], 1)[0] if tail >= 12 else default_slope
        anchor = (x[0], smooth[0]) if outside[0] else (x[-1], smooth[-1])
        curve[outside] = anchor[1] + slope * (columns[outside] - anchor[0])
    return curve.astype(np.float32)


def rectified_band(ink: np.ndarray, curve: np.ndarray, x0: int, x1: int, low: int, high: int, step: int = 1) -> np.ndarray:
    """Ink between ``low`` and ``high`` pixels below the curve, as an upright strip. Outside the image counts as empty.

    ``step`` keeps only every n-th column, which is enough for averages.
    """
    height, width = ink.shape
    columns = np.arange(x0, x1, step, dtype=np.int32)
    rows = np.rint(curve[x0:x1:step]).astype(np.int32)[None, :] + np.arange(low, high, dtype=np.int32)[:, None]
    inside = (rows >= 0) & (rows < height)
    flat = np.where(inside, rows * width + columns, 0)
    return np.where(inside, ink.ravel().take(flat), 0).astype(np.uint8)


def letter_height(ink: np.ndarray, headlines: list[Headline], config: SegmentationConfig) -> float | None:
    """Distance from the headline to the foot of the letters, in pixels, pooled over the given headlines.

    Average ink below a straightened headline forms a shelf as deep as the letters and then drops. The depth at which it
    falls to half of the shelf's height is the letter height. Long descenders are too rare to move that point, and
    unlike the line pitch it does not depend on how widely the writer spaced the lines.
    """
    if not headlines:
        return None
    reach = int(config.max_letter_height * 1.3)
    ink_sum, seen = np.zeros(reach), np.zeros(reach)
    ordered = sorted(headlines, key=lambda h: float(h.curve.mean()))
    for i, line in enumerate(ordered):
        depth = reach
        if i + 1 < len(ordered):
            pitch = float(np.median(ordered[i + 1].curve[line.x0 : line.x1] - line.curve[line.x0 : line.x1]))
            depth = int(np.clip(0.8 * pitch, 1.5 * config.min_letter_height, reach))
        ink_sum[:depth] += rectified_band(ink, line.curve, line.x0, line.x1, 0, depth, step=4).sum(axis=1)
        room = np.sort(ink.shape[0] - line.curve[line.x0 : line.x1 : 4])
        seen[:depth] += len(room) - np.searchsorted(room, np.arange(depth), side="right")
    profile = np.where(seen > 0.3 * seen[0], ink_sum / np.maximum(seen, 1), 0)
    profile = np.convolve(np.pad(profile, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    # Step off the headline itself, which can be thick, then go on until the profile stops falling: the shelf starts there.
    start, limit = 2, 40
    while start < limit and profile[start] > 0.75 * profile[:5].max():
        start += 1
    limit = max(24, start + 10)
    while start < limit and profile[start + 2] < 0.94 * profile[start]:
        start += 1
    shelf = np.maximum.accumulate(profile[start:])
    below = np.flatnonzero(profile[start:] < 0.5 * shelf) + start
    below = below[below >= config.min_letter_height]
    if len(below) == 0 or shelf[-1] < 0.02:
        return None
    return float(min(below[0], config.max_letter_height))


def trace_headlines(ink: np.ndarray, config: SegmentationConfig) -> tuple[list[Headline], float | None]:
    """Trace headlines from the strongest down. Returns them with the letter height measured on the way.

    After each find, the zone from a little above that headline to just below its letters is closed, so that rows through
    letter bodies cannot be mistaken for further headlines. The first letter height comes from a single line and can be
    off, so the search is repeated if the pooled estimate from all lines disagrees with it.
    """
    evidence = headline_evidence(ink, config)
    letters: float | None = None
    found: list[Headline] = []
    table = _TraceTable(evidence, config.headline_toll, config.headline_bend)
    for attempt in range(3):
        table.spoiled[:] = False
        found, used = _collect(ink, evidence, table, letters, config)
        strongest = max((h.score for h in found), default=0.0)
        pooled = letter_height(ink, [h for h in found if h.score >= 0.4 * strongest], config)
        if pooled is None or used is None or attempt == 2 or 0.85 <= pooled / used <= 1.18:
            letters = pooled or used
            break
        letters = pooled
    return found, letters


def _collect(
    ink: np.ndarray, evidence: np.ndarray, table: _TraceTable, letters: float | None, config: SegmentationConfig
) -> tuple[list[Headline], float | None]:
    rows, columns = evidence.shape
    width = ink.shape[1]
    sample = (np.arange(columns) * COLUMN_STEP + COLUMN_STEP // 2).clip(0, width - 1)
    closed = np.zeros(evidence.shape, bool)
    found: list[Headline] = []
    rebuilt = False
    while len(found) < config.max_lines:
        score, first, path = table.best()
        if score < config.min_headline_score:
            # Traces spoiled above may hide weaker headlines. Look once more with the closed zones wiped out.
            if rebuilt or not found:
                break
            table = _TraceTable(np.where(closed, 0, evidence), config.headline_toll, config.headline_bend)
            rebuilt = True
            continue
        x = (first + np.arange(len(path))) * COLUMN_STEP + COLUMN_STEP / 2
        y = path * ROW_STEP + ROW_STEP / 2
        x0, x1 = first * COLUMN_STEP, min(width, (first + len(path)) * COLUMN_STEP)
        slope = float(np.median([(h.curve[h.x1 - 1] - h.curve[h.x0]) / (h.x1 - h.x0) for h in found])) if found else 0.0
        line = Headline(_smooth_curve(x, y, width, config.curve_smoothing, slope), x0, x1, score)
        found.append(line)
        if letters is None:
            letters = letter_height(ink, [line], config)
        size = letters if letters is not None else float(config.min_letter_height)
        centre = line.curve[sample] / ROW_STEP
        row = np.arange(rows)[:, None]
        zone = (row >= centre - 0.6 * size / ROW_STEP) & (row <= centre + 1.1 * size / ROW_STEP)
        zone[:, : max(0, first - 4)] = False
        zone[:, first + len(path) + 4 :] = False
        closed |= zone
        table.spoil(zone)
    return found, letters
