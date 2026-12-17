"""A virtual pen with an elliptical tip.

A reed or broad pen leaves a stroke whose width depends on its direction. The tip is modelled as an ellipse that moves
along the centre-line without turning. Drawing with an ellipse directly would be slow, so the plane is transformed such
that the ellipse becomes a circle: all strokes are then drawn with OpenCV's fast round brush and the finished picture is
transformed back. The transformation used is triangular (a horizontal shear plus scaling of both axes), which keeps the
long, narrow line image long and narrow. A rotation would turn it into a huge, mostly empty square.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_SHIFT = 4  # fractional bits of the integer coordinates handed to OpenCV
_MIN_RESOLUTION = 46.0  # drawing resolution in pixels per letter unit, along the coarser axis


@dataclass(frozen=True)
class Pen:
    width: float  # typical stroke width in letter units
    aspect: float  # short axis / long axis of the tip
    angle_deg: float  # direction of the long axis: 0 horizontal, 90 vertical, positive angles rise to the right
    pressure: float = 0.0  # relative variation of the width along a stroke
    taper: float = 0.0  # thinning at the ends of a stroke

    def shape_matrix(self) -> np.ndarray:
        """Matrix S of the tip ellipse {x : x' inv(S) x <= 1}, with y pointing downwards."""
        theta = -np.radians(self.angle_deg)
        axis = np.array([np.cos(theta), np.sin(theta)])
        normal = np.array([-axis[1], axis[0]])
        # The half axes are chosen so that the stroke width averaged over all directions equals ``width``.
        long = self.width / 2 / np.sqrt((1 + self.aspect**2) / 2)
        return long**2 * (np.outer(axis, axis) + self.aspect**2 * np.outer(normal, normal))


def stroke_widths(lengths: np.ndarray, base: np.ndarray, pen: Pen, rng: np.random.Generator) -> np.ndarray:
    """Relative pen width at every point: slow pressure changes plus thinning towards both ends."""
    stroke = np.repeat(np.arange(len(lengths)), lengths)
    first = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    index = np.arange(len(stroke)) - first[stroke]
    width = base[stroke].astype(np.float64)
    if pen.pressure > 0:
        phase = rng.uniform(0.0, 2 * np.pi, (len(lengths), 2))[stroke]
        wave = 0.6 * np.sin(index * 0.16 + phase[:, 0]) + 0.4 * np.sin(index * 0.37 + phase[:, 1])
        width *= 1 + pen.pressure * wave
        width *= np.exp(rng.normal(0.0, 0.4 * pen.pressure, len(lengths)))[stroke]
    if pen.taper > 0:
        to_end = np.minimum(index, lengths[stroke] - 1 - index)
        width *= 1 - pen.taper * np.exp(-to_end / 1.8)
    return width


def draw_strokes(
    points: np.ndarray,
    lengths: np.ndarray,
    base_width: np.ndarray,
    pen: Pen,
    view: tuple[float, float, float, float],
    pixels_per_unit: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw polylines and return the ink coverage (uint8, 255 = full ink) of the given view.

    ``points`` holds all polylines one after another, ``lengths`` their sizes and ``base_width`` their relative pen
    widths. ``view`` is (left, top, right, bottom) in the units of ``points``.
    """
    left, top, right, bottom = view
    s = pen.shape_matrix()
    # Upper triangular factor: x = u11 * a + u12 * b, y = u22 * b maps the unit circle to the tip.
    u22 = np.sqrt(s[1, 1])
    u12 = s[0, 1] / u22
    u11 = np.sqrt(max(s[0, 0] - u12**2, 1e-12))
    radius = max(2.6, max(_MIN_RESOLUTION, 1.3 * pixels_per_unit) * max(u11, u22))
    ky, kx = radius / u22, radius / u11
    shear = u12 / u22

    b = (points[:, 1] - top) * ky
    a = (points[:, 0] - left - shear * (points[:, 1] - top)) * kx
    lean = -shear * (bottom - top) * kx  # shift of the bottom edge relative to the top edge
    pad = int(np.ceil(1.8 * radius)) + 2
    offset = pad + max(0.0, -lean)
    width = int(np.ceil((right - left) * kx + abs(lean))) + 2 * pad
    height = int(np.ceil((bottom - top) * ky)) + 2 * pad
    canvas = np.zeros((height, width), np.uint8)

    position = np.stack([a + offset, b + pad], axis=1)
    thickness = 2 * radius * stroke_widths(lengths, base_width, pen, rng)
    ends = np.cumsum(lengths)
    begins_here = np.ones(len(points), dtype=bool)
    begins_here[ends - 1] = False  # the last point of a stroke starts no segment
    begin = np.flatnonzero(begins_here)
    in_view = (np.maximum(position[begin, 1], position[begin + 1, 1]) > -radius) & (
        np.minimum(position[begin, 1], position[begin + 1, 1]) < height + radius
    )
    begin = begin[in_view]
    fixed = np.round(position * (1 << _SHIFT)).astype(np.int32)
    segments = np.stack([fixed[begin], fixed[begin + 1]], axis=1)
    level = np.maximum(1, np.round((thickness[begin] + thickness[begin + 1]) / 2).astype(int))
    for value in np.unique(level):
        cv2.polylines(canvas, segments[level == value], False, 255, int(value), cv2.LINE_8, _SHIFT)

    # Averaging before the reduction avoids ragged edges that would come from sampling single pixels.
    ratio = min(kx, ky) / pixels_per_unit
    if ratio > 1.3:
        size_x, size_y = (max(1, int(round(k / pixels_per_unit))) for k in (kx, ky))
        canvas = cv2.blur(canvas, (size_x, size_y))
    out_size = (
        max(8, int(round((right - left) * pixels_per_unit))),
        max(8, int(round((bottom - top) * pixels_per_unit))),
    )
    q = pixels_per_unit
    # Output pixel (i, j) has its centre at ((i + 0.5) / q, (j + 0.5) / q) in view coordinates.
    inverse = np.array(
        [[kx / q, -shear * kx / q, offset + 0.5 * (1 - shear) * kx / q], [0.0, ky / q, pad + 0.5 * ky / q]]
    )
    return cv2.warpAffine(canvas, inverse, out_size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
