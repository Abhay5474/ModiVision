"""Imitation of scanning and black-and-white conversion.

The published real crops are already binary. Their typical defects come from that step: ragged edges, filled loops,
broken thin strokes, specks, and blocky outlines where a low-resolution image was enlarged.
"""

from __future__ import annotations

import cv2
import numpy as np

from modivision.data.synth.config import InkConfig, draw

_BANK_SEED = 20_250_101


class NoiseBank:
    """Fixed noise textures that are cropped at random, which is much faster than fresh noise for every line."""

    def __init__(self, height: int = 400, width: int = 4096) -> None:
        rng = np.random.default_rng(_BANK_SEED)
        white = rng.standard_normal((height, width), dtype=np.float32)
        self.fine = self._unit(cv2.GaussianBlur(white, (0, 0), 0.8))
        self.coarse = self._unit(cv2.GaussianBlur(np.roll(white, width // 3, axis=1), (0, 0), 2.6))

    @staticmethod
    def _unit(texture: np.ndarray) -> np.ndarray:
        return (texture / texture.std()).astype(np.float32)

    @staticmethod
    def crop(texture: np.ndarray, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
        """Random window of the texture, repeated if it is too small, with random mirroring."""
        height, width = shape
        y = int(rng.integers(0, texture.shape[0]))
        x = int(rng.integers(0, texture.shape[1]))
        rows = np.arange(y, y + height) % texture.shape[0]
        if x + width <= texture.shape[1]:
            window = texture[rows, x : x + width]
        else:
            window = texture[rows[:, None], np.arange(x, x + width) % texture.shape[1]]
        return window[::-1] if rng.random() < 0.5 else window


def degrade(
    coverage: np.ndarray,
    size: tuple[int, int],
    letter_px: float,
    config: InkConfig,
    bank: NoiseBank,
    rng: np.random.Generator,
) -> np.ndarray:
    """Turn ink coverage (255 = ink) at scan resolution into the final image (dark ink on white) of the given size.

    ``letter_px`` is the letter height in scan pixels; ``size`` is (width, height) of the result.
    """
    ink = cv2.GaussianBlur(coverage, (0, 0), draw(config.blur_px, rng)).astype(np.float32)
    ink *= 1 / 255
    grain, mottle = draw(config.grain, rng), draw(config.mottle, rng)
    ink += grain * bank.crop(bank.fine, ink.shape, rng)
    ink += mottle * bank.crop(bank.coarse, ink.shape, rng)
    # Noise may eat into strokes and roughen their edges, but must not cover empty paper, hence the second condition.
    binary = ((ink > draw(config.threshold, rng)) & (cv2.dilate(coverage, np.ones((3, 3), np.uint8)) > 40)).astype(np.uint8)
    _add_specks(binary, letter_px, config, bank, rng)
    binary *= 255

    width, height = size
    if letter_px < 30 and rng.random() < config.blocky_prob:
        binary = cv2.resize(binary, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
    shrinking = binary.shape[0] > height
    result = cv2.resize(binary, (width, height), interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)
    return 255 - result


def _add_specks(
    binary: np.ndarray, letter_px: float, config: InkConfig, bank: NoiseBank, rng: np.random.Generator
) -> None:
    """Small ink spots anywhere, and occasionally a band of dense scanner noise at one end."""
    height, width = binary.shape
    expected = draw(config.speck_rate, rng) * width / letter_px
    count = min(int(rng.poisson(expected)), 600)
    if count:
        xs, ys = rng.integers(0, width, count), rng.integers(0, height, count)
        sizes = np.minimum(rng.exponential(0.022, count) * letter_px, 0.09 * letter_px)
        for x, y, size in zip(xs.tolist(), ys.tolist(), sizes.tolist(), strict=True):
            if size < 0.8:
                binary[y, x] = 1
            else:
                cv2.circle(binary, (x, y), int(round(size)), 1, -1)
    if rng.random() < config.dirty_edge_prob:
        reach = int(rng.uniform(0.5, 4.0) * letter_px)
        reach = min(reach, width)
        fade = np.linspace(0.0, 1.0, reach, dtype=np.float32)[None, :]
        noise = bank.crop(bank.fine, (height, reach), rng)
        level = rng.uniform(0.8, 1.8)
        if rng.random() < 0.5:
            binary[:, width - reach :] |= (noise + fade > 1.0 + level).astype(np.uint8)
        else:
            binary[:, :reach] |= (noise + fade[:, ::-1] > 1.0 + level).astype(np.uint8)
