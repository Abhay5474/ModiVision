"""Image clean-up operations and a config-driven pipeline that records what it did.

Conventions: grayscale images are ``uint8`` with dark ink on a light background. Ink masks are ``uint8`` arrays that
hold 1 where there is ink and 0 elsewhere. No function changes its input.

The MoDeTrans crops were already binarised by the publisher and then stored as JPEG, so the default pipeline is mild: it
thresholds, flattens printed halftone texture where there is any, and drops isolated specks. The Otsu and adaptive
methods exist for grayscale photographs and scans of other sources.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PREPROCESSING_VERSION = "prep-v1"


def _check_gray(gray: np.ndarray) -> None:
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError(f"expected a uint8 image of shape (height, width), got {gray.dtype} {gray.shape}")


# --------------------------------------------------------------------------------------------------- binarisation


def is_bilevel(gray: np.ndarray, max_middle_share: float = 0.25) -> bool:
    """True when few pixels are mid-gray, which means the image was binarised before it reached us.

    The limit is generous because JPEG compression blurs every edge, and halftone texture is almost all edges.
    """
    middle = np.count_nonzero((gray > 64) & (gray < 192))
    return middle <= max_middle_share * gray.size


def otsu_threshold(gray: np.ndarray) -> int:
    """Global threshold that best separates two gray-level classes (Otsu, 1979). Ink is ``gray <= threshold``."""
    _check_gray(gray)
    return int(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0])


def binarize_otsu(gray: np.ndarray) -> np.ndarray:
    """Ink mask from one global Otsu threshold. Suits evenly lit pages."""
    return (gray <= otsu_threshold(gray)).astype(np.uint8)


def binarize_adaptive(gray: np.ndarray, window: int = 61, k: float = 0.2, dynamic_range: float = 128.0) -> np.ndarray:
    """Ink mask from a local threshold (Sauvola and Pietikäinen, 2000). Suits stained or unevenly lit pages.

    The threshold at each pixel is ``mean * (1 + k * (std / dynamic_range - 1))`` over a square window. The window should
    span a few letters: much smaller ones hollow out thick strokes.
    """
    _check_gray(gray)
    values = gray.astype(np.float32)
    size = (window | 1, window | 1)
    mean = cv2.blur(values, size, borderType=cv2.BORDER_REPLICATE)
    square = cv2.blur(values * values, size, borderType=cv2.BORDER_REPLICATE)
    std = np.sqrt(np.maximum(square - mean * mean, 0))
    return (values < mean * (1 + k * (std / dynamic_range - 1))).astype(np.uint8)


def ink_mask(gray: np.ndarray, method: str = "auto", threshold: int = 128, window: int = 61) -> np.ndarray:
    """Ink mask by one of ``fixed``, ``otsu``, ``adaptive`` or ``auto``.

    ``auto`` uses the fixed threshold when the image is already bilevel and the adaptive method otherwise.
    """
    _check_gray(gray)
    if method == "auto":
        method = "fixed" if is_bilevel(gray) else "adaptive"
    if method == "fixed":
        return (gray < threshold).astype(np.uint8)
    if method == "otsu":
        return binarize_otsu(gray)
    if method == "adaptive":
        return binarize_adaptive(gray, window=window)
    raise ValueError(f"unknown binarisation method: {method!r}")


# -------------------------------------------------------------------------------------------------- measurements


def stroke_width(ink: np.ndarray) -> float:
    """Typical pen stroke width in pixels: twice the median ridge height of the distance transform."""
    if not ink.any():
        return 0.0
    distance = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    ridge = (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8))) & (distance >= 1)
    return float(2 * np.median(distance[ridge])) if ridge.any() else 1.0


def texture_density(ink: np.ndarray, window: int = 49) -> np.ndarray:
    """Share of neighbouring pixel pairs that differ, averaged over a window.

    Writing stays below about 0.10. Printed halftone and scanner texture lie between about 0.15 and 0.32, because they
    switch between black and white every few pixels.
    """
    change = np.zeros(ink.shape, np.float32)
    change[:, 1:] += ink[:, 1:] != ink[:, :-1]
    change[1:] += ink[1:] != ink[:-1]
    return 0.5 * cv2.blur(change, (window, window), borderType=cv2.BORDER_REFLECT)


# ------------------------------------------------------------------------------------------------------ clean-up


def descreen(
    gray: np.ndarray,
    ink: np.ndarray,
    min_density: float = 0.13,
    blur: float = 2.8,
    background_blur: float = 28.0,
    high: float = 0.17,
    low: float = 0.10,
    min_area: int = 90,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Flatten halftone texture and keep the pen strokes that stand out from it.

    Only regions whose :func:`texture_density` exceeds ``min_density`` are touched. Inside them the mask is low-pass
    filtered, the local background level is subtracted, and strokes are kept by a two-level threshold: anything above
    ``low`` that is connected to something above ``high``. Returns the new gray image, the new ink mask and the share of
    the image that was treated. In treated regions the gray image holds the softened strokes, so faint ones survive as
    gray rather than vanishing.
    """
    region = (texture_density(ink) > min_density).astype(np.uint8)
    if region.mean() < 0.002:
        return gray, ink, 0.0
    region = cv2.dilate(region, np.ones((15, 15), np.uint8))
    values = ink.astype(np.float32)
    smooth = cv2.GaussianBlur(values, (0, 0), blur)
    background = cv2.GaussianBlur(values, (0, 0), background_blur)
    # Halftone contrast shrinks towards very light and very dark backgrounds, hence the binomial scaling.
    contrast = (smooth - background) / (2 * np.sqrt(np.clip(background * (1 - background), 0.05, None)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((contrast > low).astype(np.uint8), connectivity=8)
    strong = np.zeros(count, bool)
    strong[np.unique(labels[contrast > high])] = True
    strong &= stats[:, cv2.CC_STAT_AREA] >= min_area
    strong[0] = False
    strokes = strong[labels]
    soft = 255 * (1 - np.clip((contrast - 0.5 * low) / (high - 0.5 * low), 0, 1))
    soft[~cv2.dilate(strokes.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)] = 255
    treated = region > 0
    new_gray = np.where(treated, soft, gray).astype(np.uint8)
    new_ink = np.where(treated, strokes, ink).astype(np.uint8)
    return new_gray, new_ink, float(treated.mean())


def remove_speckle(
    ink: np.ndarray,
    pen: float | None = None,
    max_area_ratio: float = 0.35,
    attach_distance: int = 3,
    crowd_window: int = 81,
    crowd_count: float = 12.0,
    crowd_area_ratio: float = 0.8,
) -> np.ndarray:
    """Drop isolated specks but keep dots, anusvara marks and the crumbs of broken strokes.

    A component is a speck when its area is below ``max_area_ratio * pen**2``. A pen dot covers roughly ``0.8 * pen**2``
    or more, so it is safe. Specks within ``attach_distance`` pixels of a larger component are kept, because thresholding
    often breaks a thin stroke into crumbs. Where specks are crowded (more than ``crowd_count`` per window) the page is
    evidently noisy there and the stricter ``crowd_area_ratio`` applies.
    """
    pen = stroke_width(ink) if pen is None else pen
    count, labels, stats, centres = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if count <= 1:
        return ink.copy()
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float32)
    small = area < max(6.0, max_area_ratio * pen * pen)
    larger = area < max(8.0, crowd_area_ratio * pen * pen)
    small[0] = larger[0] = False
    if not larger.any():
        return ink.copy()

    height, width = ink.shape
    cx = np.clip(np.nan_to_num(centres[:, 0]).astype(int), 0, width - 1)
    cy = np.clip(np.nan_to_num(centres[:, 1]).astype(int), 0, height - 1)
    if small.any():
        specks = np.zeros(ink.shape, np.float32)
        np.add.at(specks, (cy[small], cx[small]), 1.0)
        crowd = cv2.blur(specks, (crowd_window, crowd_window), borderType=cv2.BORDER_CONSTANT) * crowd_window**2
        crowded = crowd[cy, cx] > crowd_count
    else:
        crowded = np.zeros(count, bool)
    candidate = small | (larger & crowded)

    solid = (~candidate)[labels] & (ink > 0)
    reach = 2 * attach_distance + 1
    near = cv2.dilate(solid.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (reach, reach)))
    touches = np.zeros(count, bool)
    touches[np.unique(labels[(near > 0) & (ink > 0)])] = True
    keep = ~candidate | (touches & ~crowded)
    keep[0] = False
    return keep[labels].astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------- skew


def estimate_skew(ink: np.ndarray, max_degrees: float = 8.0, step: float = 0.25) -> float:
    """Angle in degrees by which text lines descend to the right, from the sharpest sheared row profile.

    Positive means the right end sits lower. Zero for an empty image. Shear replaces rotation for speed; the two agree
    closely at small angles.
    """
    if not ink.any():
        return 0.0
    small = cv2.resize(ink * 255, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
    height, width = small.shape

    def sharpness(degrees: float) -> float:
        slope = np.tan(np.radians(degrees))
        shear = np.float32([[1, 0, 0], [-slope, 1, slope * width / 2]])
        profile = cv2.warpAffine(small, shear, (width, height), flags=cv2.INTER_LINEAR).sum(axis=1)
        return float(np.square(np.diff(profile)).sum())

    coarse = np.arange(-max_degrees, max_degrees + 0.5, 1.0)
    centre = max(coarse, key=sharpness)
    fine = np.arange(centre - 1.0, centre + 1.0 + step / 2, step)
    return float(max(fine, key=sharpness))


def rotate(gray: np.ndarray, degrees: float, background: int = 255) -> np.ndarray:
    """Rotate about the centre so that a line descending to the right by ``degrees`` becomes level.

    The canvas grows so that nothing is cut off.
    """
    height, width = gray.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width, new_height = int(np.ceil(width * cos + height * sin)), int(np.ceil(width * sin + height * cos))
    matrix[0, 2] += (new_width - width) / 2
    matrix[1, 2] += (new_height - height) / 2
    return cv2.warpAffine(gray, matrix, (new_width, new_height), flags=cv2.INTER_LINEAR, borderValue=background)


def deskew(gray: np.ndarray, max_degrees: float = 8.0, min_degrees: float = 0.3) -> tuple[np.ndarray, float]:
    """Level the text. Returns the image and the skew that was removed (0.0 if it was too small to bother)."""
    degrees = estimate_skew(ink_mask(gray), max_degrees=max_degrees)
    if abs(degrees) < min_degrees:
        return gray.copy(), 0.0
    return rotate(gray, degrees), degrees


# ------------------------------------------------------------------------------------------------------ pipeline


@dataclass(frozen=True)
class PreprocessConfig:
    """Ordered steps, each ``{"op": name, **parameters}``. See :data:`OPERATIONS` for the names."""

    version: str = PREPROCESSING_VERSION
    steps: tuple[Mapping[str, Any], ...] = ({"op": "binarize"}, {"op": "descreen"}, {"op": "remove_speckle"})

    def __post_init__(self) -> None:
        for step in self.steps:
            if step.get("op") not in OPERATIONS:
                raise ValueError(f"unknown preprocessing step: {step!r}; choose from {sorted(OPERATIONS)}")

    @classmethod
    def from_yaml(cls, path: str | Path) -> PreprocessConfig:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(version=str(data["version"]), steps=tuple(data["steps"]))


@dataclass(frozen=True)
class PreprocessResult:
    gray: np.ndarray  # cleaned grayscale image
    ink: np.ndarray  # ink mask of the cleaned image
    steps: list[dict[str, Any]] = field(default_factory=list)  # what was applied, with parameters and measurements


_State = tuple[np.ndarray, np.ndarray | None]


def _step_binarize(state: _State, **options: Any) -> tuple[_State, dict[str, Any]]:
    gray, _ = state
    method = options.pop("method", "auto")
    resolved = ("fixed" if is_bilevel(gray) else "adaptive") if method == "auto" else method
    ink = ink_mask(gray, method=resolved, **options)
    return (gray, ink), {"method": resolved, "ink_share": round(float(ink.mean()), 4)}


def _step_descreen(state: _State, **options: Any) -> tuple[_State, dict[str, Any]]:
    gray, ink = _require_ink(state)
    gray, ink, share = descreen(gray, ink, **options)
    return (gray, ink), {"treated_share": round(share, 4)}


def _step_remove_speckle(state: _State, **options: Any) -> tuple[_State, dict[str, Any]]:
    gray, ink = _require_ink(state)
    cleaned = remove_speckle(ink, **options)
    removed = (ink > 0) & (cleaned == 0)
    # The gray halo around a removed speck goes with it, but never pixels next to ink that stays.
    halo = cv2.dilate(removed.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    halo &= cv2.dilate(cleaned, np.ones((3, 3), np.uint8)) == 0
    return (np.where(halo, 255, gray).astype(np.uint8), cleaned), {"removed_pixels": int(removed.sum())}


def _step_deskew(state: _State, **options: Any) -> tuple[_State, dict[str, Any]]:
    gray, ink = state
    levelled, degrees = deskew(gray, **options)
    if degrees and ink is not None:
        ink = (rotate(ink * 255, degrees, background=0) > 127).astype(np.uint8)
    return (levelled, ink), {"skew_degrees": degrees}


def _step_median(state: _State, **options: Any) -> tuple[_State, dict[str, Any]]:
    gray, ink = state
    return (cv2.medianBlur(gray, options.get("size", 3)), ink), {}


def _require_ink(state: _State) -> tuple[np.ndarray, np.ndarray]:
    gray, ink = state
    if ink is None:
        raise ValueError("this preprocessing step needs a 'binarize' step before it")
    return gray, ink


OPERATIONS: dict[str, Callable[..., tuple[_State, dict[str, Any]]]] = {
    "binarize": _step_binarize,
    "descreen": _step_descreen,
    "remove_speckle": _step_remove_speckle,
    "deskew": _step_deskew,
    "median": _step_median,
}


def preprocess(gray: np.ndarray, config: PreprocessConfig | None = None) -> PreprocessResult:
    """Run the configured steps in order and record each one with its parameters and measurements."""
    _check_gray(gray)
    config = PreprocessConfig() if config is None else config
    state: _State = (gray, None)
    log: list[dict[str, Any]] = []
    for step in config.steps:
        options = {key: value for key, value in step.items() if key != "op"}
        state, measured = OPERATIONS[step["op"]](state, **options)
        log.append({"op": step["op"], "parameters": options, "measured": measured})
    gray, ink = state
    return PreprocessResult(gray=gray, ink=ink_mask(gray) if ink is None else ink, steps=log)


def describe_steps(steps: Sequence[Mapping[str, Any]]) -> str:
    """One readable line per applied step, for logs and reports."""
    return "\n".join(f"{i + 1}. {s['op']} {dict(s['parameters'])} -> {dict(s['measured'])}" for i, s in enumerate(steps))
