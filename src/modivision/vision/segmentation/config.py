"""Parameters of the text line segmenter."""

from __future__ import annotations

from dataclasses import dataclass

SEGMENTATION_VERSION = "lines-v1"


@dataclass(frozen=True)
class SegmentationConfig:
    """All tunable parameters. Lengths are in pixels of the input image unless stated otherwise."""

    version: str = SEGMENTATION_VERSION
    line_height: int = 96

    # Tracing headlines
    headline_window: int = 80  # length over which headline coverage is averaged
    headline_clearance: int = 10  # distance above the headline that should be mostly empty
    max_slope: float = 0.15  # steepest headline, as rise over run
    slope_steps: int = 7
    headline_toll: float = 0.33  # evidence below this works against a trace
    headline_bend: float = 0.06  # cost of moving one map row
    min_headline_score: float = 6.0
    curve_smoothing: float = 32.0
    max_lines: int = 12
    min_letter_height: int = 16
    max_letter_height: int = 170

    # Choosing rows. Distances are in letter heights.
    min_hanging_strokes: int = 3
    clear_headline_score: float = 25.0  # below this a headline must also have strokes along much of its length
    min_stroke_share: float = 0.2  # ... namely along at least this share
    min_pitch: float = 1.2  # two rows that share columns cannot be closer than this
    min_visible_depth: float = 0.6  # a row at the bottom edge must show this much of its letters
    same_row_tolerance: float = 0.5  # headline pieces side by side that differ by less are one row

    # Giving ink to rows
    max_loose_cost: float = 1.6  # ink without a headline is dropped beyond this distance, in letter heights

    min_bare_share: float = 0.15  # a row without a headline needs this share of the ink of a typical row

    # Cutting out line images, as shares of line_height
    letter_share: float = 0.36  # height of the letters below the headline
    headline_position: float = 0.36  # distance of the headline from the top
    stroke_pitch: float = 0.17  # typical distance between neighbouring upright strokes
    max_stretch: float = 2.6  # limits of the separate correction of the width
    min_stretch: float = 0.7
    side_margin: int = 8  # white pixels added left and right
