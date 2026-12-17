"""Give every piece of ink to the line it belongs to.

The rule of thumb is that Modi letters hang from their headline, so ink that is connected to exactly one headline belongs
to that line however far it reaches into its neighbours. Only two cases need more care: strokes that connect two
headlines, which are cut, and loose ink that touches no headline, which goes to the line it is closest to.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from modivision.vision.segmentation.config import SegmentationConfig
from modivision.vision.segmentation.rows import Row

DROPPED = -1
_EIGHT = np.ones((3, 3), np.uint8)
_FAR = 1 << 14


@dataclass(frozen=True)
class Assignment:
    """Owner of every ink pixel: ``k + 1`` for row ``k``, ``DROPPED`` for discarded ink, 0 where there is no ink."""

    owner: np.ndarray  # int16, same shape as the image
    rows: list[Row]  # the given rows plus any found without a headline, top to bottom
    bridges: int  # strokes that had to be cut because they connect two lines


# ------------------------------------------------------------------------------------- ink connected to a headline


def _headline_zones(shape: tuple[int, int], rows: list[Row], letters: float) -> np.ndarray:
    """Map of headline strokes: ``k + 1`` within the thickness of headline ``k``, 0 elsewhere."""
    height, width = shape
    zones = np.zeros(shape, np.uint8)
    x = np.arange(width)
    for k, row in enumerate(rows):
        columns = x[max(0, int(row.x0 - 0.5 * letters)) : min(width, int(row.x1 + 0.5 * letters))]
        levels = np.rint(row.curve[columns]).astype(np.int32)[None, :] + np.arange(-row.half, row.half + 1)[:, None]
        inside = (levels >= 0) & (levels < height)
        zones[levels[inside], np.broadcast_to(columns, levels.shape)[inside]] = k + 1
    return zones


def _anchors(labels: np.ndarray, count: int, zones: np.ndarray, rows: int, min_columns: float) -> np.ndarray:
    """Boolean table (component, row): does the component contain a real piece of that headline?

    A piece is real when it spans at least ``min_columns`` image columns. A pen stroke that merely crosses a gap in the
    headline spans only its own thickness.
    """
    width = labels.shape[1]
    ys, xs = np.nonzero((zones > 0) & (labels > 0))
    key = (zones[ys, xs].astype(np.int64) - 1) * count + labels[ys, xs]
    unique = np.unique(key * width + xs)
    columns = np.bincount(unique // width, minlength=rows * count).reshape(rows, count)
    return (columns >= min_columns).T


def _geodesic(mask: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Number of 8-connected steps inside the mask from the seeds; a large value where unreachable."""
    open_ = mask.astype(np.uint8)
    front = cv2.bitwise_and(seeds.astype(np.uint8), open_)
    distance = np.zeros(mask.shape, np.uint16)
    while cv2.countNonZero(front):
        cv2.subtract(open_, front, dst=open_)
        cv2.add(distance, open_, dst=distance, dtype=cv2.CV_16U)
        front = cv2.bitwise_and(cv2.dilate(front, _EIGHT), open_)
    result = distance.astype(np.int32)
    result[(open_ > 0) | ~mask] = _FAR
    return result


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Start and end (exclusive) of each run of True values."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], flags.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _split_bridge(
    piece: np.ndarray, top: np.ndarray, bottom: np.ndarray, depth: np.ndarray, letters: float, pen: float
) -> np.ndarray:
    """Decide which part of a stroke between two headlines belongs to the lower line. Returns that part as a mask.

    ``piece`` is the connected ink strictly between the two headlines, ``top`` and ``bottom`` are its pixels that touch
    the upper and the lower one, ``depth`` is the distance of every pixel below the upper headline.

    Ascenders of the lower line are mostly loops: they stand on their headline with two feet, so where two feet meet is
    where the lower line's ink ends. A single stroke is usually a descender of the upper line whose tip touches the
    headline below, and goes to the upper line whole, unless it is pinched somewhere on the way, which is what an
    accidental touch of two strokes looks like.
    """
    from_top = _geodesic(piece, top)
    from_bottom = _geodesic(piece, bottom)
    length = int(from_top[bottom].min())
    slack = int(0.6 * pen) + 1
    cut = length + 1

    feet = _runs(bottom.any(axis=0))
    joins: list[int] = []
    if len(feet) >= 2:
        reach = []
        for a, b in feet:
            foot = np.zeros_like(bottom)
            foot[:, a:b] = bottom[:, a:b]
            climb = int(from_top[foot].min())
            reach.append((climb, a, b, from_top + _geodesic(piece, foot) <= climb + slack))
        for i, first in enumerate(reach):
            for second in reach[i + 1 :]:
                if second[1] - first[2] < 0.8 * pen or max(first[0], second[0]) - length > 1.5 * letters:
                    continue
                common = first[3] & second[3]
                if common.any():
                    joins.append(int(from_top[common].max()))
    if joins:
        apex = min(joins)
        # A join right at the headline is just a ragged tip, not a loop.
        if length - apex >= max(1.5 * pen, 0.12 * letters) and depth[(from_top == apex) & piece].max() > 0.45 * letters:
            cut = apex - int(0.5 * pen)

    if cut > length and pen >= 5:
        thickness = cv2.distanceTransform(piece.astype(np.uint8), cv2.DIST_L2, 3)
        free = (from_top + from_bottom <= length + slack) & (depth > 0.6 * letters)
        levels = from_top[free]
        if len(levels):
            start, stop = int(levels.min()), length - int(pen)
            if stop - start > 1.5 * pen:
                profile = np.zeros(length + 2, np.float32)
                np.maximum.at(profile, np.minimum(levels, length + 1), thickness[free])
                part = np.where(profile[start:stop] > 0, profile[start:stop], np.inf)
                solid = part[np.isfinite(part)]
                narrow = int(np.argmin(part))
                if len(solid) and part[narrow] <= 0.5 * np.median(solid) and np.median(solid) - part[narrow] >= 1.5:
                    cut = start + narrow

    # Side branches follow whichever end they are closer to, measured along the stroke and relative to the cut.
    return piece & (from_top - from_bottom > 2 * cut - length)


def _tail_below(
    mask: np.ndarray, below: Row, x: np.ndarray, rows_y: np.ndarray, entry: tuple[int, int], letters: float, pen: float
) -> np.ndarray | None:
    """The end of a descender that runs through a bare stretch of the next headline, or None.

    Only where nothing else hangs from the headline nearby is it clear that the stroke below continues the one above.
    """
    curve = below.curve[x]
    hanging = mask & (rows_y > curve + below.half) & (rows_y < curve + 2.0 * letters)
    touch = (hanging & (rows_y <= curve + below.half + 1.5)).any(axis=0)
    low, high = entry[0] - 1.2 * letters, entry[1] + 1.2 * letters
    runs = [r for r in _runs(touch) if x[r[0]] < high and x[r[1] - 1] >= low]
    if len(runs) != 1:
        return None
    a, b = runs[0]
    if x[a] > entry[1] + 1.5 * pen or x[b - 1] < entry[0] - 1.5 * pen or b - a > 3 * pen:
        return None
    _, pieces = cv2.connectedComponents(hanging.astype(np.uint8), connectivity=8)
    names = np.unique(pieces[:, a:b][hanging[:, a:b] & (rows_y <= curve[a:b] + below.half + 1.5)])
    return np.isin(pieces, names[names > 0])


def _share_component(
    mask: np.ndarray,
    x: np.ndarray,
    rows_y: np.ndarray,
    members: np.ndarray,
    rows: list[Row],
    letters: float,
    pen: float,
) -> tuple[np.ndarray, int]:
    """Divide a component that contains pieces of several headlines. Returns the owners inside its window."""
    local = np.zeros(mask.shape, np.int16)
    bridges = 0
    first, last = rows[members[0]], rows[members[-1]]
    local[mask & (rows_y < first.curve[x] - first.half)] = members[0] + 1
    local[mask & (rows_y > last.curve[x] + last.half)] = members[-1] + 1
    for k in members:
        local[mask & (np.abs(rows_y - rows[k].curve[x]) <= rows[k].half)] = k + 1
    for upper, lower in zip(members[:-1], members[1:], strict=True):
        above, below = rows[upper], rows[lower]
        depth = rows_y - above.curve[x]
        rise = below.curve[x] - rows_y
        region = mask & (depth > above.half) & (rise > below.half)
        count, pieces, boxes, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=8)
        top = region & (depth <= above.half + 1.5)
        bottom = region & (rise <= below.half + 1.5)
        has_top, has_bottom = np.zeros(count, bool), np.zeros(count, bool)
        has_top[np.unique(pieces[top])] = True
        has_bottom[np.unique(pieces[bottom])] = True
        choice = np.where(has_bottom & ~has_top, lower + 1, upper + 1).astype(np.int16)
        local[region] = choice[pieces[region]]
        for piece in np.flatnonzero(has_top & has_bottom):
            if piece == 0:
                continue
            px, py, pw, ph = boxes[piece, :4]
            view = (slice(py, py + ph), slice(px, px + pw))
            body = pieces[view] == piece
            feet = bottom[view] & body
            lower_part = _split_bridge(body, top[view] & body, feet, depth[view], letters, pen)
            local[view][lower_part] = lower + 1
            bridges += 1
            if not lower_part.any():
                for a, b in _runs(feet.any(axis=0)):
                    tail = _tail_below(mask, below, x, rows_y, (x[px + a], x[px + b - 1]), letters, pen)
                    if tail is not None:
                        local[tail] = upper + 1
    return local, bridges


# --------------------------------------------------------------------------------------------------------- loose ink


def _find_bare_rows(
    loose: np.ndarray, stats: np.ndarray, labels: np.ndarray, rows: list[Row], letters: float, config: SegmentationConfig
) -> list[Row]:
    """Rows of text without a headline, such as dates and signatures, made up of loose components.

    They must be about as tall as letters, at least a couple of letters wide, clear of the neighbouring rows, and not cut
    off by the image border.
    """
    height, width = labels.shape
    candidate = np.zeros(len(stats), bool)
    for c in loose:
        x0, y0, w, h, _ = stats[c]
        middle = min(width - 1, int(x0 + w / 2))
        levels = np.array([r.curve[middle] for r in rows])
        active = np.array([r.x0 - 2 * letters <= x0 + w and x0 <= r.x1 + 2 * letters for r in rows])
        above = levels[active & (levels <= y0 + h / 2)]
        below = levels[active & (levels > y0 + h / 2)]
        clear_above = len(above) == 0 or y0 + 0.5 * h - above.max() > 1.25 * letters
        clear_below = len(below) == 0 or below.min() - (y0 + h) > 0.35 * letters
        candidate[c] = clear_above and clear_below and y0 > 1 and y0 + h < height - 1 and h > 0.15 * letters
    if not candidate.any():
        return []
    mask = candidate[labels].astype(np.uint8)
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, int(1.2 * letters) | 1), np.uint8))
    joined = cv2.dilate(joined, np.ones((int(0.3 * letters) | 1, 1), np.uint8))
    count, groups, boxes, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    found = []
    for g in range(1, count):
        x0, y0, w, h, _ = boxes[g]
        inside = (groups[y0 : y0 + h, x0 : x0 + w] == g) & (mask[y0 : y0 + h, x0 : x0 + w] > 0)
        ys = np.flatnonzero(inside.any(axis=1))
        tall = ys[-1] - ys[0] + 1
        strokes = len(_runs(inside.any(axis=0)))
        if w < 2.0 * letters or not 0.5 * letters <= tall <= 6.0 * letters or (strokes < 3 and w < 4 * letters):
            continue
        parts = np.unique(labels[y0 : y0 + h, x0 : x0 + w][inside])
        letter_like = stats[parts, cv2.CC_STAT_HEIGHT] >= 0.4 * letters
        if stats[parts[letter_like], cv2.CC_STAT_AREA].sum() < 0.6 * stats[parts, cv2.CC_STAT_AREA].sum():
            continue
        nearest = min(rows, key=lambda r: abs(float(r.curve[min(width - 1, x0 + w // 2)]) - y0))
        slope = np.polyfit(np.arange(width), nearest.curve, 1)[0]
        tops = [np.flatnonzero(inside[:, a:b].any(axis=1))[0] for a, b in _runs(inside.any(axis=0))]
        start = y0 + float(np.median(tops))
        curve = (start + slope * (np.arange(width) - (x0 + w / 2))).astype(np.float32)
        found.append(Row(curve, int(x0), int(x0 + w), 0.0, 5))
    return found


def _place_loose(
    ink: np.ndarray,
    owner: np.ndarray,
    labels: np.ndarray,
    stats: np.ndarray,
    centres: np.ndarray,
    loose: np.ndarray,
    rows: list[Row],
    letters: float,
    pen: float,
    config: SegmentationConfig,
) -> np.ndarray:
    """Owner for every loose component: the row that is nearest in distance and in plausibility, or ``DROPPED``."""
    height, width = ink.shape
    result = np.full(len(stats), DROPPED, np.int16)
    if len(loose) == 0:
        return result
    wanted = np.zeros(len(stats), bool)
    wanted[loose] = True
    ys, xs = np.nonzero(wanted[labels])
    names = labels[ys, xs]
    order = np.argsort(names, kind="stable")
    ys, xs, names = ys[order], xs[order], names[order]
    present, starts = np.unique(names, return_index=True)

    x = np.clip(centres[present, 0], 0, width - 1).astype(int)
    y = centres[present, 1]
    area = stats[present, cv2.CC_STAT_AREA]
    extent = np.maximum(stats[present, cv2.CC_STAT_WIDTH], stats[present, cv2.CC_STAT_HEIGHT])
    top = stats[present, cv2.CC_STAT_TOP]
    foot = top + stats[present, cv2.CC_STAT_HEIGHT]
    dot = (extent <= 2.2 * pen) & (area >= 0.4 * pen * pen)

    cost = np.full((len(rows), len(present)), np.inf)
    gaps = np.full((len(rows), len(present)), np.inf)
    level = np.stack([(y - row.curve[x]) / letters for row in rows])  # 0 at the headline, 1 at the foot of the letters
    for k in range(len(rows)):
        mine = owner == k + 1
        if not mine.any():
            continue
        half_size = (width // 2 + 1, height // 2 + 1)
        away = cv2.resize((~mine).astype(np.uint8), half_size, interpolation=cv2.INTER_NEAREST)
        distance = cv2.distanceTransform(away, cv2.DIST_L2, 3) * 2
        gaps[k] = np.minimum.reduceat(distance[ys // 2, xs // 2], starts) / letters
        misplaced = np.where(level[k] < 0, -level[k], 1.3 * np.maximum(0, level[k] - 1))
        cost[k] = gaps[k] + 0.6 * misplaced + np.where(dot & (level[k] > 1), 0.25, 0)
    best = cost.argmin(axis=0)
    index = np.arange(len(present))
    lowest, gap, depth = cost[best, index], gaps[best, index], level[best, index]
    keep = lowest <= config.max_loose_cost
    keep &= ~((area < 0.5 * pen * pen) & (gap > 0.3))  # too small for a dot and too far away for a crumb
    keep &= ~((top <= 1) & (depth < 0))  # foot of a line above the image
    start = depth - (y - top) / letters
    keep &= ~((foot >= height - 1) & (start > 1.15))  # top of a line below the image
    keep &= ~((foot >= height - 0.3 * letters) & (start > 1.3))
    result[present[keep]] = best[keep] + 1
    return result


# ------------------------------------------------------------------------------------------------------- entry point


def assign_ink(ink: np.ndarray, rows: list[Row], letters: float, pen: float, config: SegmentationConfig) -> Assignment:
    """Assign all ink to rows, which must be ordered from top to bottom. May add rows that have no headline."""
    if not rows:
        return Assignment(np.where(ink > 0, DROPPED, 0).astype(np.int16), [], 0)
    bridged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, _EIGHT)
    count, labels, stats, centres = cv2.connectedComponentsWithStats(bridged, connectivity=8)
    zones = _headline_zones(ink.shape, rows, letters)
    anchored = _anchors(labels, count, zones, len(rows), min_columns=max(2.0 * pen, 0.2 * letters))
    anchored[0] = False
    holders = anchored.sum(axis=1)

    single = np.zeros(count, np.int16)
    single[holders == 1] = anchored[holders == 1].argmax(axis=1) + 1
    loose = np.flatnonzero(holders == 0)
    loose = loose[loose > 0]
    bare = _find_bare_rows(loose, stats, labels, rows, letters, config)
    owner = single[labels]

    y = np.arange(ink.shape[0], dtype=np.float32)[:, None]
    bridges = 0
    for component in np.flatnonzero(holders >= 2):
        x0, y0, w, h = stats[component, :4]
        window = (slice(y0, y0 + h), slice(x0, x0 + w))
        mask = labels[window] == component
        members = np.flatnonzero(anchored[component])
        local, cuts = _share_component(mask, np.arange(x0, x0 + w), y[y0 : y0 + h], members, rows, letters, pen)
        owner[window][mask] = local[mask]
        bridges += cuts

    if bare:
        rows = rows + bare
        for k, row in enumerate(bare, start=len(rows) - len(bare)):
            for c in loose:
                cx, cy = centres[c]
                depth = cy - row.curve[int(np.clip(cx, 0, ink.shape[1] - 1))]
                if row.x0 - 0.3 * letters <= cx < row.x1 + 0.3 * letters and -0.7 * letters < depth < 1.8 * letters:
                    single[c] = k + 1
        loose = loose[single[loose] == 0]
        owner = np.where(owner == 0, single[labels], owner)
    placed = _place_loose(ink, owner, labels, stats, centres, loose, rows, letters, pen, config)
    owner = np.where((owner == 0) & (labels > 0), placed[labels], owner).astype(np.int16)
    owner[ink == 0] = 0

    order = sorted(range(len(rows)), key=lambda k: float(rows[k].curve.mean()))
    if order != list(range(len(rows))):
        rename = np.zeros(len(rows) + 2, np.int16)
        rename[-1] = DROPPED
        for new, old in enumerate(order):
            rename[old + 1] = new + 1
        owner = rename[owner]
        rows = [rows[k] for k in order]
    return Assignment(owner, rows, bridges)
