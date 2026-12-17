"""Segmentation checks on drawn lines with known geometry."""

import cv2
import numpy as np
import pytest

from modivision.vision.segmentation.lines import SegmentationConfig, segment_lines


def page(levels, slope=0.0, width=1000, height=460, letter=44, pen=7, pitch=26, speckle=0, x0=60, x1=940):
    """Headlines with upright strokes hanging from them, which is all the segmenter knows about Modi writing."""
    image = np.full((height, width), 255, np.uint8)
    rng = np.random.default_rng(0)
    for level in levels:
        y = lambda x, level=level: int(level + slope * (x - width / 2))  # noqa: E731
        cv2.line(image, (x0, y(x0)), (x1, y(x1)), 0, pen)
        for x in range(x0 + 20, x1 - 10, pitch):
            cv2.line(image, (x, y(x)), (x + int(rng.integers(-4, 5)), y(x) + letter - int(rng.integers(0, 6))), 0, pen)
    for _ in range(speckle):
        image[int(rng.integers(height)), int(rng.integers(width))] = 0
    return image


@pytest.mark.parametrize("levels", [[150], [100, 260], [60, 190, 320], [40, 130, 220, 310, 400]])
def test_counts_and_orders_parallel_lines(levels):
    lines = segment_lines(page(levels))
    assert [line.index for line in lines] == list(range(len(levels)))
    for line, level in zip(lines, levels, strict=True):
        assert line.bbox[1] < level < line.bbox[3]
        assert line.bbox[0] == pytest.approx(57, abs=6) and line.bbox[2] == pytest.approx(944, abs=6)


def test_sloped_and_noisy_lines():
    assert len(segment_lines(page([110, 280], slope=0.05))) == 2
    assert len(segment_lines(page([110, 280], speckle=1500))) == 2


def test_line_images_follow_the_contract():
    config = SegmentationConfig()
    for line in segment_lines(page([100, 260])):
        assert line.image.dtype == np.uint8 and line.image.shape[0] == config.line_height
        assert (line.image[:, : config.side_margin] == 255).all()
        headline = int((255 - line.image.astype(int)).sum(axis=1).argmax())
        assert headline == pytest.approx(config.headline_position * config.line_height, abs=3)


def test_height_and_width_are_normalised_separately():
    """The same writing, stretched vertically as the publisher did, must give nearly the same line image."""
    natural = page([120], letter=44, pitch=26)
    stretched = cv2.resize(natural, (1000, 920), interpolation=cv2.INTER_LINEAR)
    a, b = (segment_lines(image)[0].image for image in (natural, stretched))
    assert b.shape[1] == pytest.approx(a.shape[1], rel=0.08)


def test_ink_of_other_lines_is_removed():
    image = page([100, 230])
    cv2.line(image, (500, 100), (500, 200), 0, 7)  # a long descender that reaches towards the next line
    first, second = segment_lines(image)
    assert first.bbox[3] > 190
    assert second.bbox[1] > 190


def test_blank_and_invalid_input():
    assert segment_lines(np.full((200, 300), 255, np.uint8)) == []
    with pytest.raises(ValueError):
        segment_lines(np.zeros((10, 10, 3), np.uint8))
