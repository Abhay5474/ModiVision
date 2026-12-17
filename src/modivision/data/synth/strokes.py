"""Turn font glyphs into pen centre-lines.

Real Modi lines vary in stroke width by a factor of five or more and often show the thick-thin contrast of a reed pen.
Scaling, dilating or eroding a filled glyph outline cannot imitate that: counters close and thin parts vanish.
Instead every glyph outline is rasterised once, thinned to its centre-line and stored as a few smooth polylines.
The renderer can then redraw the same letter with any pen.

The horizontal bar that the fonts attach to every letter is removed here. In manuscripts the headline is one long
ruled stroke drawn before the letters (Pandey 2011, Unicode document L2/11-212R2, section 4.10), so the renderer draws
it separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Neighbour weights for an 8-bit code, starting at north and going clockwise.
_NEIGHBOUR_WEIGHTS = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], dtype=np.float32)


def _thinning_tables() -> tuple[np.ndarray, np.ndarray]:
    """Lookup tables of the two Zhang-Suen sub-iterations: 1 where a pixel with that neighbourhood is deleted."""
    tables = np.zeros((2, 256), dtype=np.uint8)
    for code in range(256):
        p = [(code >> k) & 1 for k in range(8)]  # p[0]=north, p[2]=east, p[4]=south, p[6]=west
        transitions = sum(p[k] == 0 and p[(k + 1) % 8] == 1 for k in range(8))
        if not (2 <= sum(p) <= 6 and transitions == 1):
            continue
        north, east, south, west = p[0], p[2], p[4], p[6]
        tables[0, code] = not (north and east and south) and not (east and south and west)
        tables[1, code] = not (north and east and west) and not (north and south and west)
    return tables[0], tables[1]


_THIN_A, _THIN_B = _thinning_tables()


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a binary mask (non-zero is ink). Returns a uint8 mask of 0 and 1."""
    image = np.pad((mask > 0).astype(np.uint8), 1)
    while True:
        removed = 0
        for table in (_THIN_A, _THIN_B):
            codes = cv2.filter2D(image, -1, _NEIGHBOUR_WEIGHTS, borderType=cv2.BORDER_CONSTANT)
            delete = cv2.LUT(codes, table) & image
            removed += int(cv2.countNonZero(delete))
            image -= delete
        if removed == 0:
            return image[1:-1, 1:-1]


@dataclass
class _Edge:
    nodes: list[int]  # node ids at both ends; equal for a loop
    points: np.ndarray  # (N, 2) pixel coordinates as x, y, from nodes[0] to nodes[1]


def _arc_length(points: np.ndarray) -> float:
    return float(np.hypot(*np.diff(points, axis=0).T).sum()) if len(points) > 1 else 0.0


def _trace(skeleton: np.ndarray) -> tuple[dict[int, np.ndarray], list[_Edge]]:
    """Split a one-pixel skeleton into nodes (ends and junctions) and the paths between them."""
    padded = np.pad(skeleton, 1)
    count = cv2.filter2D(padded, -1, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.float32)) * padded
    is_node = ((count != 2) & (padded > 0)).astype(np.uint8)
    n_labels, labels = cv2.connectedComponents(is_node, connectivity=8)
    ys, xs = np.nonzero(labels)
    node_ids = labels[ys, xs]
    nodes = {
        k: np.array([xs[node_ids == k].mean(), ys[node_ids == k].mean()]) for k in range(1, n_labels)
    }
    path = padded.astype(bool) & (is_node == 0)
    neighbours = [(-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    edges: list[_Edge] = []

    def follow(y: int, x: int, came_from: int) -> tuple[list[tuple[int, int]], int]:
        """Walk along path pixels until a node other than the immediate start is reached."""
        points = []
        steps = 0
        while True:
            points.append((x, y))
            path[y, x] = False
            steps += 1
            following = None
            for dy, dx in neighbours:
                if path[y + dy, x + dx]:
                    following = (y + dy, x + dx)
                    break
            touching = [int(labels[y + dy, x + dx]) for dy, dx in neighbours if labels[y + dy, x + dx]]
            others = [k for k in touching if k != came_from]
            if others:
                return points, others[0]
            if touching and steps > 2:
                return points, touching[0]
            if following is None:
                return points, 0
            y, x = following

    for y0, x0 in zip(ys, xs, strict=True):
        start = int(labels[y0, x0])
        for dy, dx in neighbours:
            if path[y0 + dy, x0 + dx]:
                walked, end = follow(y0 + dy, x0 + dx, start)
                points = np.array([nodes[start], *walked, *([nodes[end]] if end else [])], dtype=np.float64)
                if not end:
                    end = max(nodes) + 1
                    nodes[end] = points[-1]
                edges.append(_Edge([start, end], points))
    # Closed curves without any junction, for example the digit zero.
    for y0, x0 in zip(*np.nonzero(path), strict=True):
        if path[y0, x0]:
            walked, _ = follow(int(y0), int(x0), 0)
            node = max(nodes, default=0) + 1
            nodes[node] = np.array(walked[0], dtype=np.float64)
            edges.append(_Edge([node, node], np.array([*walked, walked[0]], dtype=np.float64)))
    for node in nodes:
        nodes[node] = nodes[node] - 1.0
    for edge in edges:
        edge.points = edge.points - 1.0
    return nodes, edges


def _degrees(edges: list[_Edge]) -> dict[int, int]:
    degree: dict[int, int] = {}
    for edge in edges:
        for node in edge.nodes:
            degree[node] = degree.get(node, 0) + 1
    return degree


def _contract_short_links(nodes: dict[int, np.ndarray], edges: list[_Edge], limit: float) -> list[_Edge]:
    """Merge junction pairs joined by a very short path. Thinning splits one crossing into two such junctions."""
    while True:
        degree = _degrees(edges)
        short = [
            e
            for e in edges
            if e.nodes[0] != e.nodes[1] and min(degree[n] for n in e.nodes) >= 3 and _arc_length(e.points) < limit
        ]
        if not short:
            return edges
        link = min(short, key=lambda e: _arc_length(e.points))
        keep, drop = link.nodes
        middle = (nodes[keep] + nodes[drop]) / 2
        nodes[keep] = middle
        edges = [e for e in edges if e is not link]
        for edge in edges:
            for side in (0, 1):
                if edge.nodes[side] in (keep, drop):
                    edge.nodes[side] = keep
                    edge.points[0 if side == 0 else -1] = middle


def _direction(edge: _Edge, side: int, reach: float) -> np.ndarray:
    """Unit vector pointing from the given end into the edge, measured over about ``reach`` pixels."""
    points = edge.points if side == 0 else edge.points[::-1]
    steps = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    target = points[min(int(np.searchsorted(steps, reach)), len(points) - 1)]
    vector = target - points[0]
    return vector / max(float(np.hypot(*vector)), 1e-9)


def _link_strokes(edges: list[_Edge], reach: float, max_turn_deg: float) -> list[np.ndarray]:
    """Join paths through junctions where one continues the other, the way a pen would."""
    ends_at: dict[int, list[tuple[int, int]]] = {}
    for i, edge in enumerate(edges):
        for side in (0, 1):
            ends_at.setdefault(edge.nodes[side], []).append((i, side))
    partner: dict[tuple[int, int], tuple[int, int]] = {}
    for ends in ends_at.values():
        vectors = [_direction(edges[i], side, reach) for i, side in ends]
        candidates = []
        for a in range(len(ends)):
            for b in range(a + 1, len(ends)):
                turn = np.degrees(np.arccos(np.clip(-float(vectors[a] @ vectors[b]), -1.0, 1.0)))
                if turn <= max_turn_deg or len(ends) == 2:
                    candidates.append((turn, a, b))
        used: set[int] = set()
        for _, a, b in sorted(candidates):
            if a not in used and b not in used:
                used |= {a, b}
                partner[ends[a]] = ends[b]
                partner[ends[b]] = ends[a]
    strokes: list[np.ndarray] = []
    visited: set[int] = set()

    def run(i: int, side: int) -> list[np.ndarray]:
        """Collect points starting at ``side`` of edge ``i`` and continuing through linked junctions."""
        pieces = []
        while i not in visited:
            visited.add(i)
            points = edges[i].points if side == 0 else edges[i].points[::-1]
            pieces.append(points if not pieces else points[1:])
            following = partner.get((i, 1 - side))
            if following is None:
                break
            i, side = following
        return pieces

    for i in range(len(edges)):
        for side in (0, 1):
            if i not in visited and (i, side) not in partner:
                strokes.append(np.concatenate(run(i, side)))
    for i in range(len(edges)):  # what is left are closed loops
        if i not in visited:
            strokes.append(np.concatenate(run(i, 0)))
    return strokes


def resample(points: np.ndarray, spacing: float) -> np.ndarray:
    """Points at equal distances along a polyline, always keeping both ends."""
    steps = np.hypot(*np.diff(points, axis=0).T)
    keep = np.concatenate([[True], steps > 1e-9])
    points, steps = points[keep], steps[steps > 1e-9]
    if len(points) < 2:
        return points
    position = np.concatenate([[0.0], np.cumsum(steps)])
    n = max(2, int(round(position[-1] / spacing)) + 1)
    at = np.linspace(0.0, position[-1], n)
    return np.stack([np.interp(at, position, points[:, 0]), np.interp(at, position, points[:, 1])], axis=1)


def smooth(points: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along an equally spaced polyline. Open ends stay in place, closed curves stay closed."""
    if len(points) < 4 or sigma <= 0:
        return points
    radius = max(1, int(np.ceil(3 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    closed = bool(np.allclose(points[0], points[-1]))
    if closed:
        ring = points[:-1]
        index = np.arange(-radius, len(ring) + radius) % len(ring)
        padded = ring[index]
    else:
        index = np.arange(1, radius + 1)
        head = 2 * points[0] - points[np.minimum(index, len(points) - 1)][::-1]
        tail = 2 * points[-1] - points[np.maximum(len(points) - 1 - index, 0)]
        padded = np.concatenate([head, points, tail])
    out = np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in (0, 1)], axis=1)
    if closed:
        return np.concatenate([out, out[:1]])
    out[0], out[-1] = points[0], points[-1]
    return out


@dataclass(frozen=True)
class StrokeSettings:
    """Extraction parameters. Lengths are multiples of the glyph's own stroke width unless noted."""

    pixels_per_stroke: float = 14.0  # rasterisation scale; thinning needs roughly 10 pixels or more
    prune: float = 0.75  # side branches shorter than this are thinning artefacts
    contract: float = 0.9  # junctions closer than this belong to one crossing
    smoothing: float = 0.55
    spacing: float = 0.28  # distance between neighbouring output points
    max_turn_deg: float = 62.0  # sharpest bend at which a stroke is considered to continue through a junction


def _cut_bar(nodes: dict[int, np.ndarray], edges: list[_Edge], bar_y: float, half: float, reach: float) -> list[_Edge]:
    """Remove the headline bar from the path graph and reconnect strokes that cross it.

    Stretches that run along the bar are dropped. A stroke that crosses the bar meets it in two separate junctions, one
    above and one below; those are merged again so that the pen passes through without lifting.
    """
    kept: list[_Edge] = []
    next_node = max(nodes, default=0) + 1
    for edge in edges:
        inside = np.abs(edge.points[:, 1] - bar_y) <= half
        if not inside.any():
            kept.append(edge)
            continue
        drop = np.zeros(len(inside), dtype=bool)
        bounds = np.flatnonzero(np.diff(np.concatenate([[0], inside.view(np.int8), [0]])))
        for start, stop in zip(bounds[::2], bounds[1::2], strict=True):
            if np.ptp(edge.points[start:stop, 0]) > reach or (start == 0 and stop == len(inside)):
                drop[start:stop] = True
        if not drop.any():
            kept.append(edge)
            continue
        bounds = np.flatnonzero(np.diff(np.concatenate([[0], (~drop).view(np.int8), [0]])))
        for start, stop in zip(bounds[::2], bounds[1::2], strict=True):
            if stop - start < 2:
                continue
            ends = [edge.nodes[0], edge.nodes[1]]
            if start > 0:
                ends[0] = next_node
                nodes[next_node] = edge.points[start]
                next_node += 1
            if stop < len(drop):
                ends[1] = next_node
                nodes[next_node] = edge.points[stop - 1]
                next_node += 1
            kept.append(_Edge(ends, edge.points[start:stop].copy()))

    above, below = [], []
    for edge in kept:
        for side in (0, 1):
            node = edge.nodes[side]
            if abs(nodes[node][1] - bar_y) <= 1.6 * half:
                heading = _direction(edge, side, reach)[1]
                (above if heading < 0 else below).append((edge, side))
    pairs = sorted(
        (float(np.hypot(*(nodes[a.nodes[i]] - nodes[b.nodes[j]]))), k, m)
        for k, (a, i) in enumerate(above)
        for m, (b, j) in enumerate(below)
    )
    used_above: set[int] = set()
    used_below: set[int] = set()
    for gap, k, m in pairs:
        if gap > 1.3 * reach or k in used_above or m in used_below:
            continue
        used_above.add(k)
        used_below.add(m)
        (a, i), (b, j) = above[k], below[m]
        keep, drop_node = a.nodes[i], b.nodes[j]
        if keep == drop_node:
            continue
        middle = (nodes[keep] + nodes[drop_node]) / 2
        nodes[keep] = middle
        for edge in kept:
            for side in (0, 1):
                if edge.nodes[side] in (keep, drop_node):
                    edge.nodes[side] = keep
                    edge.points[0 if side == 0 else -1] = middle
    return kept


def centerlines(
    mask: np.ndarray,
    stroke_px: float,
    bar_y: float | None = None,
    bar_half_px: float = 0.0,
    settings: StrokeSettings = StrokeSettings(),
) -> list[np.ndarray]:
    """Centre-line polylines of an ink mask, in pixel coordinates (x right, y down).

    ``stroke_px`` is the typical stroke width. If ``bar_y`` is given, whatever runs along that row within
    ``bar_half_px`` is treated as the headline bar and dropped.
    """
    nodes, edges = _trace(thin(mask))
    if bar_y is not None:
        edges = _cut_bar(nodes, edges, bar_y, bar_half_px, stroke_px)
    for _ in range(2):  # removing one spur can turn a junction into a plain point and expose another
        degree = _degrees(edges)
        edges = [
            e
            for e in edges
            if not (
                sorted(degree[n] for n in e.nodes)[0] == 1
                and sorted(degree[n] for n in e.nodes)[1] >= 3
                and _arc_length(e.points) < settings.prune * stroke_px
            )
        ]
    edges = _contract_short_links(nodes, edges, settings.contract * stroke_px)
    strokes = _link_strokes(edges, reach=1.1 * stroke_px, max_turn_deg=settings.max_turn_deg)
    spacing = settings.spacing * stroke_px
    out = []
    for points in strokes:
        fine = resample(points, 1.0)
        if len(fine) >= 2:
            out.append(resample(smooth(fine, settings.smoothing * stroke_px), spacing))
    out.extend(_dots(mask, stroke_px))
    return out


def _dots(mask: np.ndarray, stroke_px: float) -> list[np.ndarray]:
    """Short strokes for compact blobs such as the anusvara, which thinning reduces to almost nothing."""
    dots = []
    n, _, stats, centres = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    for k in range(1, n):
        width, height = stats[k, cv2.CC_STAT_WIDTH], stats[k, cv2.CC_STAT_HEIGHT]
        if max(width, height) <= 2.1 * stroke_px:
            reach = 0.18 * stroke_px
            dots.append(centres[k] + np.array([[-reach, -reach / 3], [0.0, 0.0], [reach, reach / 3]]))
    return dots
