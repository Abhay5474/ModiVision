"""Configuration of the synthetic line renderer.

Most settings describe how a property varies between writers. Such a setting is a list of values at evenly spaced
quantiles: ``[0.06, 0.10, 0.20]`` means minimum 0.06, median 0.10, maximum 0.20, with straight interpolation between
them. Two values therefore give a uniform distribution. This makes it possible to enter a distribution measured on real
lines directly.

Lengths are in letter units unless stated otherwise: 1.0 is the distance from the headline to the baseline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

SYNTH_VERSION = "synth-v1"

Quantiles = Annotated[tuple[float, ...], Field(min_length=1)]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]


def draw(values: Quantiles, rng: np.random.Generator) -> float:
    """Sample from a distribution given by its values at evenly spaced quantiles."""
    if len(values) == 1:
        return float(values[0])
    position = rng.random() * (len(values) - 1)
    k = min(int(position), len(values) - 2)
    return float(values[k] + (position - k) * (values[k + 1] - values[k]))


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PageConfig(_Section):
    """Placement of the line inside the image."""

    line_height: int = Field(96, ge=32)  # output height in pixels
    letter_px: Quantiles = (34.0, 38.5, 40.0, 42.0, 48.0)  # headline to baseline in output pixels
    headline_px: Quantiles = (27.0, 31.0, 32.0, 33.0, 37.0)  # row of the headline in output pixels
    margin_px: Quantiles = (2.0, 5.0, 14.0)  # blank columns left and right of the ink
    slope: Quantiles = (-0.03, -0.008, 0.0, 0.008, 0.03)  # rise per unit of width


class LayoutConfig(_Section):
    """Spelling variants, letter proportions and spacing."""

    font_weights: dict[str, float] = {}  # relative frequency by font file stem; missing fonts count as 1
    contextual_prob: Probability = 0.8  # letters of neighbouring syllables may join (for example kara)
    merge_vowel_length_prob: Probability = 0.85  # one sign for i/ī and one for u/ū, the usual practice
    swap_vowel_length_prob: Probability = 0.08  # chance per sign of using the partner sign
    letter_width: Quantiles = (0.62, 0.8, 0.95, 1.12, 1.5)  # horizontal scale of the letters
    tracking: Quantiles = (-0.14, -0.04, 0.04, 0.15, 0.6)  # extra space between syllables
    tracking_jitter: Quantiles = (0.02, 0.05, 0.1)
    slant: Quantiles = (-0.12, 0.05, 0.18, 0.3, 0.55)  # rightward shift per unit of height
    word_gap_prob: Probability = 0.12  # share of writers who leave visible gaps between words
    word_gap: Quantiles = (0.15, 0.35, 0.9)
    blank_field_prob: Probability = 0.02  # a long gap under a continuing headline, as left for names
    blank_field: Quantiles = (2.0, 6.0)


class ShapeConfig(_Section):
    """Deviation of letter shapes from the font outlines."""

    writer_warp: Quantiles = (0.015, 0.035, 0.07)  # deformation shared by all copies of a letter in the line
    letter_warp: Quantiles = (0.008, 0.02, 0.045)  # extra deformation of every single letter
    warp_wavelength: Quantiles = (0.9, 2.6)
    rotation_deg: Quantiles = (0.5, 1.5, 4.0)  # standard deviations of the per-letter jitter from here on
    scale: Quantiles = (0.015, 0.04, 0.09)
    shift_y: Quantiles = (0.005, 0.02, 0.06)
    mark_shift: Quantiles = (0.01, 0.04, 0.12)  # vowel signs and dots relative to their letter
    ascender_growth: Quantiles = (0.0, 0.0, 0.15, 0.5, 1.3)  # extra length of strokes above the headline
    descender_growth: Quantiles = (0.0, 0.0, 0.3, 1.2, 3.2)  # extra length of tails below the baseline


class PenConfig(_Section):
    stroke_width: Quantiles = (0.055, 0.09, 0.125, 0.16, 0.25)
    nib_aspect: Quantiles = (0.35, 0.6, 0.8, 1.0)  # short axis / long axis of the pen tip; 1.0 is a round pen
    nib_angle_deg: Quantiles = (0.0, 35.0, 70.0)  # direction of the long axis, 0 horizontal, 90 vertical
    pressure: Quantiles = (0.03, 0.12, 0.3)  # relative variation of stroke width along a stroke
    taper: Quantiles = (0.0, 0.2, 0.6)  # thinning towards stroke ends


class HeadlineConfig(_Section):
    prob: Probability = 0.97
    weight: Quantiles = (0.6, 0.95, 1.4)  # thickness relative to what the pen gives for a horizontal stroke
    wave: Quantiles = (0.01, 0.03, 0.07)
    overhang_left: Quantiles = (0.0, 0.1, 0.35, 1.1, 4.0)
    overhang_right: Quantiles = (0.0, 0.0, 0.2, 0.8, 4.0)
    gap_prob: Probability = 0.06  # share of lines whose headline is interrupted
    double_prob: Probability = 0.06  # share of lines whose headline was drawn twice


class InkConfig(_Section):
    """Scanning, binarisation and dirt."""

    scan_letter_px: Quantiles = (15.0, 24.0, 34.0, 55.0, 85.0)  # letter height when the page was made black and white
    blur_px: Quantiles = (0.45, 0.65, 1.0)  # in scan pixels
    threshold: Quantiles = (0.28, 0.45, 0.62)  # low values thicken strokes and fill loops, high values break them
    grain: Quantiles = (0.02, 0.08, 0.2)  # fine noise before binarisation: rough edges
    mottle: Quantiles = (0.0, 0.05, 0.18)  # coarser noise before binarisation: broken strokes and blobs
    blocky_prob: Probability = 0.35  # low-resolution scans enlarged without smoothing
    speck_rate: Quantiles = (0.0, 0.02, 0.1, 0.25, 3.0)  # specks per letter height of width
    dirty_edge_prob: Probability = 0.05  # dense scanner noise at one end of the line
    neighbour_prob: Probability = 0.3  # remains of the line above or below


class SynthConfig(_Section):
    """All settings of :class:`modivision.data.synth.render.LineSynthesizer`."""

    version: str = SYNTH_VERSION
    page: PageConfig = PageConfig()
    layout: LayoutConfig = LayoutConfig()
    shape: ShapeConfig = ShapeConfig()
    pen: PenConfig = PenConfig()
    headline: HeadlineConfig = HeadlineConfig()
    ink: InkConfig = InkConfig()


def load_synth_config(path: str | Path) -> SynthConfig:
    """Read a YAML file. Keys that are left out keep their defaults; unknown keys are errors."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return SynthConfig.model_validate(raw)
