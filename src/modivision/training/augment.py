"""Batched line-image augmentation that runs on the training device.

Works on ink maps (1 = ink, 0 = background) of shape ``[N, 1, H, W]``. Every line gets its own random parameters. The
geometry step changes line widths, so the new widths are returned with the images.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict
from torch import Tensor


class AugmentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    geometry_prob: float = 0.9
    slant: float = 0.3  # largest horizontal shift per unit of height
    slope: float = 0.015  # largest rise per unit of width
    scale_x: tuple[float, float] = (0.85, 1.18)
    scale_y: tuple[float, float] = (0.8, 1.12)
    shift_y: float = 0.06  # fraction of the height
    elastic_prob: float = 0.7
    elastic_amplitude: float = 0.035  # fraction of the height
    elastic_cell: float = 0.4  # spacing of the displacement grid, fraction of the height
    stroke_prob: float = 0.6
    stroke_threshold: tuple[float, float] = (0.22, 0.62)  # low thickens strokes, high thins them
    speckle_prob: float = 0.3
    speckle_density: float = 0.004
    dropout_prob: float = 0.3
    dropout_density: float = 0.006
    erase_prob: float = 0.25
    erase_width: tuple[float, float] = (0.1, 0.5)  # fraction of the height
    max_erasures: int = 3


def _uniform(n: int, low: float, high: float, device: torch.device) -> Tensor:
    return torch.rand(n, device=device) * (high - low) + low


def _chosen(n: int, probability: float, device: torch.device) -> Tensor:
    return (torch.rand(n, device=device) < probability).float()


@torch.no_grad()
def augment(ink: Tensor, widths: Tensor, cfg: AugmentConfig, width_multiple: int = 32) -> tuple[Tensor, Tensor]:
    """Return augmented images and their new widths. The output width is a multiple of ``width_multiple``."""
    if not cfg.enabled:
        return ink, widths
    ink, widths = _geometry(ink.float(), widths, cfg, width_multiple)
    ink = _strokes(ink, cfg)
    ink = _speckle(ink, cfg)
    return _erase(ink, widths, cfg), widths


def _geometry(ink: Tensor, widths: Tensor, cfg: AugmentConfig, multiple: int) -> tuple[Tensor, Tensor]:
    n, _, h, w_in = ink.shape
    dev = ink.device
    on = _chosen(n, cfg.geometry_prob, dev)
    sx = 1 + on * (_uniform(n, *cfg.scale_x, dev) - 1)
    sy = 1 + on * (_uniform(n, *cfg.scale_y, dev) - 1)
    shear = on * _uniform(n, -cfg.slant, cfg.slant, dev)
    slope = on * _uniform(n, -cfg.slope, cfg.slope, dev)
    shift = on * _uniform(n, -cfg.shift_y, cfg.shift_y, dev) * h
    # A sheared line needs extra room on both sides so that no letter is pushed out of the image.
    extra = shear.abs() * h / 2
    new_widths = torch.ceil((widths + 2 * extra) * sx).long().clamp(min=multiple // 2)
    w_out = math.ceil(int(new_widths.max()) / multiple) * multiple

    x = torch.arange(w_out, device=dev, dtype=torch.float32)[None, None, :]
    y = torch.arange(h, device=dev, dtype=torch.float32)[None, :, None] - (h - 1) / 2
    view = (n, 1, 1)
    src_x = x / sx.view(view) - extra.view(view) + shear.view(view) * y
    src_y = y / sy.view(view) + shift.view(view) + slope.view(view) * (x / sx.view(view) - widths.view(view) / 2)
    src_y = src_y + (h - 1) / 2

    cell = max(2.0, cfg.elastic_cell * h)
    coarse = torch.randn(n, 2, math.ceil(h / cell) + 2, math.ceil(w_out / cell) + 2, device=dev)
    field = F.interpolate(coarse, size=(h, w_out), mode="bicubic", align_corners=True)
    strength = _chosen(n, cfg.elastic_prob, dev) * _uniform(n, 0.3, 1.0, dev) * cfg.elastic_amplitude * h
    src_x = src_x + field[:, 0] * strength.view(view)
    src_y = src_y + field[:, 1] * strength.view(view)

    grid = torch.stack([(2 * src_x + 1) / w_in - 1, (2 * src_y + 1) / h - 1], dim=-1)
    return F.grid_sample(ink, grid, mode="bilinear", padding_mode="zeros", align_corners=False), new_widths


def _strokes(ink: Tensor, cfg: AugmentConfig) -> Tensor:
    """Thicken or thin strokes: blur, then re-threshold softly at a random level."""
    n, dev = ink.shape[0], ink.device
    kernel = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=dev) / 16
    blurred = F.conv2d(ink, kernel.view(1, 1, 1, 5), padding=(0, 2))
    blurred = F.conv2d(blurred, kernel.view(1, 1, 5, 1), padding=(2, 0))
    threshold = _uniform(n, *cfg.stroke_threshold, dev).view(n, 1, 1, 1)
    changed = torch.sigmoid((blurred - threshold) * 14)
    on = _chosen(n, cfg.stroke_prob, dev).view(n, 1, 1, 1)
    return on * changed + (1 - on) * ink


def _speckle(ink: Tensor, cfg: AugmentConfig) -> Tensor:
    """Add small ink specks and knock small holes into strokes."""
    n, _, h, w = ink.shape
    dev = ink.device
    size = (n, 1, h // 2, w // 2)

    def blobs(probability: float, density: float) -> Tensor:
        rate = (_chosen(n, probability, dev) * _uniform(n, 0.1, 1.0, dev) * density).view(n, 1, 1, 1)
        return F.interpolate((torch.rand(size, device=dev) < rate).float(), size=(h, w), mode="nearest")

    ink = ink * (1 - blobs(cfg.dropout_prob, cfg.dropout_density))
    return torch.maximum(ink, blobs(cfg.speckle_prob, cfg.speckle_density))


def _erase(ink: Tensor, widths: Tensor, cfg: AugmentConfig) -> Tensor:
    """Blank out a few narrow vertical strips, so the sequence model has to use context."""
    n, _, h, w = ink.shape
    dev = ink.device
    x = torch.arange(w, device=dev)[None, :]
    keep = torch.ones(n, w, device=dev)
    for _ in range(cfg.max_erasures):
        on = _chosen(n, cfg.erase_prob, dev)[:, None]
        width = (_uniform(n, *cfg.erase_width, dev) * h)[:, None]
        start = (torch.rand(n, device=dev) * widths)[:, None]
        keep = keep * (1 - on * ((x >= start) & (x < start + width)).float())
    return ink * keep[:, None, None, :]
