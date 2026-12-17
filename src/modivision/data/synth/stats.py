"""Appearance statistics of line images, used to compare synthetic lines with real ones.

Every statistic is computed from the pixels of one line image in the project convention (uint8, dark ink on light
ground, fixed height), so real and synthetic lines are measured in exactly the same way. Lengths are divided by the
letter height, which is the distance from the headline to the baseline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from modivision.data.synth.strokes import thin

INK_THRESHOLD = 128


@dataclass(frozen=True)
class LineStats:
    letter_height: float  # headline to baseline, pixels
    headline_y: float  # mean row of the headline, pixels
    stroke_width: float  # median width of letter strokes / letter height
    stroke_contrast: float  # stroke width in the thickest of four directions / width in the thinnest
    thin_direction: float  # direction of the thinnest strokes, degrees; 0 is horizontal, 45 rises to the right
    headline_width: float  # median headline thickness / letter height
    ink_density: float  # share of ink between headline and baseline
    ink_above: float  # ink above the headline / ink in the letter band
    ink_below: float  # ink below the baseline / ink in the letter band
    slant: float  # rightward shift per unit of height
    headline_wave: float  # deviation of the headline from a straight line / letter height
    overhang_left: float  # headline before the first letter / letter height
    overhang_right: float  # headline after the last letter / letter height
    pieces_per_unit: float  # separate ink components (specks excluded) per letter height of width
    specks_per_unit: float  # tiny components per letter height of width
    edge_roughness: float  # contour length / contour length after smoothing
    text_width: float  # from the first to the last letter / letter height

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def trace_headline(ink: np.ndarray, reach: int = 41) -> tuple[np.ndarray, int, int] | None:
    """Row of the headline for every column plus its first and last column, or None if no headline is found.

    The headline is the dominant long horizontal structure. It is located by a morphological opening with a horizontal
    element and then followed from column to column, so a wavy or sloping line is handled.
    """
    height, width = ink.shape
    reach = min(reach, max(9, width // 3))
    grown = cv2.dilate(ink, np.ones((3, 1), np.uint8))
    bars = cv2.morphologyEx(grown, cv2.MORPH_OPEN, np.ones((1, reach), np.uint8))
    ys, xs = np.nonzero(bars)
    if len(ys) < reach:
        return None
    best: tuple[float, float, int] | None = None
    for slope in np.arange(-0.12, 0.1201, 0.01):
        rows = np.round(ys - slope * (xs - width / 2)).astype(int) + height
        profile = np.bincount(np.clip(rows, 0, 3 * height - 1), minlength=3 * height).astype(float)
        profile = np.convolve(profile, np.ones(3), "same")
        score = float((profile**2).sum())
        if best is None or score > best[0]:
            best = (score, float(slope), int(profile.argmax()) - height)
    _, slope, row = best
    columns = np.arange(0, width, 2)
    half = max(5, round(0.09 * height))
    found_x, found_y = [], []
    for x in columns:
        centre = row + slope * (x - width / 2)
        top, bottom = int(max(0, centre - half)), int(min(height, centre + half + 1))
        hits = np.flatnonzero(bars[top:bottom, x]) if bottom > top else np.zeros(0)
        if len(hits):
            found_x.append(x)
            found_y.append(top + float(np.median(hits)))
    if len(found_x) < 8:
        return None
    path = np.interp(np.arange(width), found_x, found_y)
    kernel = np.hanning(33)[1:-1]
    padded = np.pad(path, 15, mode="edge")
    return np.convolve(padded, kernel / kernel.sum(), "valid"), int(found_x[0]), int(found_x[-1])


def _run_lengths_through(ink: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Vertical ink run length that contains the given row, per column (0 where that pixel is background)."""
    height, width = ink.shape
    lengths = np.zeros(width, dtype=int)
    for x in range(width):
        y = int(np.clip(round(rows[x]), 0, height - 1))
        near = [k for k in (y, y - 1, y + 1) if 0 <= k < height and ink[k, x]]
        if near:
            top = bottom = near[0]
            while top > 0 and ink[top - 1, x]:
                top -= 1
            while bottom < height - 1 and ink[bottom + 1, x]:
                bottom += 1
            lengths[x] = bottom - top + 1
    return lengths


def _straighten(ink: np.ndarray, rows: np.ndarray, above: int, below: int) -> np.ndarray:
    width = ink.shape[1]
    map_x = np.tile(np.arange(width, dtype=np.float32), (above + below, 1))
    map_y = (rows[None, :] + np.arange(-above, below)[:, None]).astype(np.float32)
    return cv2.remap(ink, map_x, map_y, cv2.INTER_NEAREST, borderValue=0)


def _letter_height(strip: np.ndarray, origin: int, headline_px: float) -> float:
    """Distance from the headline to the row where the ink below it thins out."""
    profile = np.convolve(strip.sum(axis=1).astype(float), np.ones(3) / 3, "same")
    first = origin + int(np.ceil(headline_px / 2)) + 2
    below = profile[first:]
    if len(below) < 12:
        return float("nan")
    densest = int(np.argmax(below[: 2 * len(below) // 3]))
    level = float(np.mean(below[: densest + 1])) if densest >= 6 else float(np.mean(below[:12]))
    start = max(densest, 6)
    sparse = np.flatnonzero(below[start:] < 0.5 * level)
    end = start + int(sparse[0]) if len(sparse) else len(below) - 1
    return float(first - origin + end)


def _slant(band: np.ndarray) -> float:
    """Shear that makes the letters most upright: the one with the sharpest column profile."""
    ys, xs = np.nonzero(band)
    if len(ys) < 50:
        return float("nan")
    middle = band.shape[0] / 2
    size = band.shape[1] + 2 * band.shape[0] + 4
    best, best_score = 0.0, -1.0
    for shear in np.linspace(-0.5, 0.9, 36):
        # Each pixel is shared between two neighbouring columns, so that no shear is favoured by rounding.
        position = xs + shear * (ys - middle) + band.shape[0]
        column = np.floor(position).astype(int)
        share = position - column
        profile = np.bincount(column, 1 - share, size) + np.bincount(column + 1, share, size)
        score = float((np.diff(np.convolve(profile, (0.25, 0.5, 0.25), "same")) ** 2).sum())
        if score > best_score:
            best, best_score = float(shear), score
    return best


def _width_by_direction(ink: np.ndarray, skeleton: np.ndarray, width_at: np.ndarray) -> tuple[float, float]:
    """Ratio between the widest and the thinnest of four stroke directions, and the thinnest direction in degrees."""
    blurred = cv2.GaussianBlur(ink.astype(np.float32), (0, 0), 1.0)
    dx, dy = cv2.Sobel(blurred, cv2.CV_32F, 1, 0), cv2.Sobel(blurred, cv2.CV_32F, 0, 1)
    sigma = 2.0
    jxx, jyy, jxy = (cv2.GaussianBlur(p, (0, 0), sigma) for p in (dx * dx, dy * dy, dx * dy))
    on = skeleton > 0
    # The stroke runs at right angles to the dominant gradient. Rows grow downwards, hence the sign change.
    angle = (np.degrees(0.5 * np.arctan2(2 * jxy[on], (jxx - jyy)[on])) + 90.0) % 180.0
    angle = (180.0 - angle) % 180.0
    coherence = np.hypot(jxx - jyy, 2 * jxy)[on] / np.maximum((jxx + jyy)[on], 1e-6)
    clear = coherence > 0.6
    sector = np.round(angle / 45.0).astype(int) % 4
    medians = np.full(4, np.nan)
    for k in range(4):
        chosen = width_at[on][clear & (sector == k)]
        if len(chosen) >= 12:
            medians[k] = np.median(chosen)
    if np.isfinite(medians).sum() < 3:
        return float("nan"), float("nan")
    return float(np.nanmax(medians) / np.nanmin(medians)), float(45.0 * np.nanargmin(medians))


def _contour_length(mask: np.ndarray) -> float:
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return float(sum(cv2.arcLength(c, True) for c in contours))


def measure_line(image: np.ndarray) -> LineStats | None:
    """Measure one line image. Returns None if no headline can be found."""
    ink = (image < INK_THRESHOLD).astype(np.uint8)
    traced = trace_headline(ink)
    if traced is None:
        return None
    rows, bar_first, bar_last = traced
    height, width = ink.shape
    runs = _run_lengths_through(ink, rows)
    touched = runs[bar_first : bar_last + 1]
    touched = touched[touched > 0]
    if len(touched) < 8:
        return None
    # Columns that hold nothing but the headline have the shortest runs.
    headline_px = float(np.quantile(touched, 0.2))
    above, below = int(height * 0.6), height
    strip = _straighten(ink, rows, above, below)
    letter = _letter_height(strip, above, headline_px)
    if not np.isfinite(letter) or letter < 8:
        return None

    margin = int(np.ceil(headline_px / 2)) + 1
    band = strip[above + margin : above + int(round(letter)) + 1]
    columns = np.flatnonzero(band.sum(axis=0) >= max(2, 0.12 * letter))
    if len(columns) < 8:
        return None
    first, last = int(columns[0]), int(columns[-1])
    text_px = max(1, last - first + 1)

    count, labels, info, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    area = info[:, cv2.CC_STAT_AREA]
    skeleton = thin(band)
    width_at = np.maximum(2 * cv2.distanceTransform(np.pad(band, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] - 1, 1.0)
    widths = width_at[skeleton > 0]
    if len(widths) < 10:
        return None
    stroke = float(np.median(widths))
    speck = area < max(4.0, 0.6 * stroke**2)
    speck[0] = False
    pieces = int((~speck[1:]).sum())

    clean = np.isin(labels, np.flatnonzero(~speck)).astype(np.uint8) * ink
    sigma = max(0.8, 0.25 * stroke)
    smoothed = (cv2.GaussianBlur(clean.astype(np.float32), (0, 0), sigma) > 0.5).astype(np.uint8)
    straight = np.polyval(np.polyfit(np.arange(width), rows, 1), np.arange(width))
    band_ink = float(band.sum())
    contrast, thin_direction = _width_by_direction(band, skeleton, width_at)
    return LineStats(
        letter_height=letter,
        headline_y=float(rows.mean()),
        stroke_width=stroke / letter,
        stroke_contrast=contrast,
        thin_direction=thin_direction,
        headline_width=headline_px / letter,
        ink_density=float(band[:, first : last + 1].mean()),
        ink_above=float(strip[: above - margin].sum() / max(band_ink, 1)),
        ink_below=float(strip[above + int(round(letter)) + 2 :].sum() / max(band_ink, 1)),
        slant=_slant(band),
        headline_wave=float(np.std((rows - straight)[bar_first : bar_last + 1]) / letter),
        overhang_left=max(0.0, first - bar_first) / letter,
        overhang_right=max(0.0, bar_last - last) / letter,
        pieces_per_unit=pieces / (text_px / letter),
        specks_per_unit=float(speck.sum()) / (width / letter),
        edge_roughness=_contour_length(clean) / max(_contour_length(smoothed), 1.0),
        text_width=text_px / letter,
    )
