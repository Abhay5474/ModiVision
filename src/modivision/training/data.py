"""Datasets, batching and collation for crop-level training.

One training item is a crop: an ordered list of line images and one transcription. Batches are built by a pixel budget
instead of a fixed size, because crops differ widely in how much writing they hold.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from modivision.text.normalize import normalize_target
from modivision.text.vocab import Vocabulary

WIDTH_MULTIPLE = 32


def scaled_width(width: int, height: int, target_height: int) -> int:
    return max(8, round(width * target_height / height))


def decode_line(png: bytes, target_height: int) -> np.ndarray:
    """Decode a line image and scale it to the model's input height."""
    image = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("line image could not be decoded")
    if image.shape[0] != target_height:
        size = (scaled_width(image.shape[1], image.shape[0], target_height), target_height)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return image


class CropDataset(Dataset):
    """Crops backed by an Arrow table, so worker processes share the encoded images instead of copying them."""

    def __init__(
        self,
        png: pa.Array,
        rows: list[np.ndarray],
        line_widths: list[np.ndarray],
        texts: list[str],
        ids: list[str],
        line_height: int,
        vocab: Vocabulary,
    ) -> None:
        self.png = png
        self.rows = rows
        self.line_widths = line_widths  # widths at line_height, known without decoding
        self.texts = texts
        self.ids = ids
        self.line_height = line_height
        self.targets = [np.asarray(vocab.encode(t), dtype=np.int64) for t in texts]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        lines = [decode_line(self.png[int(r)].as_py(), self.line_height) for r in self.rows[i]]
        return {"id": self.ids[i], "lines": lines, "target": self.targets[i], "text": self.texts[i]}

    def subset(self, keep: Callable[[int], bool]) -> CropDataset:
        chosen = [i for i in range(len(self)) if keep(i)]
        new = object.__new__(CropDataset)
        new.png, new.line_height = self.png, self.line_height
        for name in ("rows", "line_widths", "texts", "ids", "targets"):
            values = getattr(self, name)
            setattr(new, name, [values[i] for i in chosen])
        return new


def load_crops(cache: str | Path, texts: dict[str, str], line_height: int, vocab: Vocabulary) -> CropDataset:
    """Real crops from a line cache. ``texts`` maps the wanted sample ids to their raw transcriptions."""
    table = pq.read_table(cache, columns=["sample_id", "line_index", "width", "height", "png"])
    table = table.filter(pc.is_in(table["sample_id"], value_set=pa.array(list(texts)))).combine_chunks()
    sample_ids = table["sample_id"].to_pylist()
    line_index, width, height = (table[c].to_numpy() for c in ("line_index", "width", "height"))
    by_sample: dict[str, list[int]] = {}
    for row, sample_id in enumerate(sample_ids):
        by_sample.setdefault(sample_id, []).append(row)
    ids = [s for s in texts if s in by_sample]
    rows = [np.asarray(sorted(by_sample[s], key=lambda r: line_index[r])) for s in ids]
    widths = [np.asarray([scaled_width(int(width[r]), int(height[r]), line_height) for r in rr]) for rr in rows]
    png = table["png"].cast(pa.large_binary()).combine_chunks()
    return CropDataset(png, rows, widths, [normalize_target(texts[s]) for s in ids], ids, line_height, vocab)


def load_synthetic(
    cache: str | Path, line_height: int, vocab: Vocabulary, limit: int | None = None, fonts: Sequence[str] | None = None
) -> CropDataset:
    """Pre-rendered synthetic lines, one line per item. ``cache`` is a Parquet file or a folder of Parquet parts."""
    files = sorted(Path(cache).glob("*.parquet")) if Path(cache).is_dir() else [Path(cache)]
    columns = ["text", "font_name", "width", "height", "png"]
    table = pa.concat_tables([pq.read_table(file, columns=columns) for file in files])
    if fonts:
        table = table.filter(pc.is_in(table["font_name"], value_set=pa.array(list(fonts))))
    if limit:
        table = table.slice(0, limit)
    table = table.combine_chunks()
    width, height = table["width"].to_numpy(), table["height"].to_numpy()
    widths = [np.asarray([scaled_width(int(w), int(h), line_height)]) for w, h in zip(width, height, strict=True)]
    texts = [normalize_target(t) for t in table["text"].to_pylist()]
    png = table["png"].cast(pa.large_binary()).combine_chunks()
    n = len(texts)
    return CropDataset(
        png, [np.asarray([i]) for i in range(n)], widths, texts, [f"synth/{i}" for i in range(n)], line_height, vocab
    )


def feasible(dataset: CropDataset, horizontal_stride: int) -> np.ndarray:
    """Whether each crop has enough time steps for CTC to emit its target, counting blanks between doubled symbols."""
    out = np.zeros(len(dataset), dtype=bool)
    for i, (widths, target) in enumerate(zip(dataset.line_widths, dataset.targets, strict=True)):
        steps = sum(math.ceil(int(w) / horizontal_stride) for w in widths)
        out[i] = steps >= len(target) + int((target[1:] == target[:-1]).sum())
    return out


class PixelBudgetSampler(Sampler[list[int]]):
    """Groups crops with similar line widths into batches under a padded-width budget.

    The budget is ``number of lines x widest line`` in the batch, which is what determines memory and time.
    """

    def __init__(
        self,
        dataset: CropDataset,
        max_padded_width: int,
        max_crops: int = 64,
        shuffle: bool = True,
        seed: int = 0,
        window: int = 512,
    ) -> None:
        self.widest = np.asarray([int(w.max()) for w in dataset.line_widths])
        self.n_lines = np.asarray([len(w) for w in dataset.line_widths])
        self.budget, self.max_crops = max_padded_width, max_crops
        self.shuffle, self.seed, self.window = shuffle, seed, window
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng((self.seed, self.epoch))
        order = rng.permutation(len(self.widest)) if self.shuffle else np.arange(len(self.widest))
        batches: list[list[int]] = []
        for start in range(0, len(order), self.window):
            chunk = order[start : start + self.window]
            batch: list[int] = []
            lines = widest = 0
            for i in chunk[np.argsort(self.widest[chunk], kind="stable")].tolist():
                new_lines, new_widest = lines + int(self.n_lines[i]), max(widest, int(self.widest[i]))
                if batch and (new_lines * new_widest > self.budget or len(batch) >= self.max_crops):
                    batches.append(batch)
                    batch, new_lines, new_widest = [], int(self.n_lines[i]), int(self.widest[i])
                batch.append(i)
                lines, widest = new_lines, new_widest
            if batch:
                batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)


@dataclass
class CropBatch:
    images: Tensor  # uint8 [N, 1, H, W], white background
    widths: Tensor  # [N]
    lines_per_crop: list[int]
    targets: Tensor  # all targets concatenated
    target_lengths: Tensor  # [B]
    texts: list[str]
    ids: list[str]

    def pin_memory(self) -> CropBatch:
        for name in ("images", "widths", "targets", "target_lengths"):
            setattr(self, name, getattr(self, name).pin_memory())
        return self


def pad_lines(lines: Sequence[np.ndarray]) -> tuple[Tensor, Tensor]:
    """Stack variable-width uint8 lines on a white canvas."""
    widths = [line.shape[1] for line in lines]
    canvas_width = math.ceil(max(widths) / WIDTH_MULTIPLE) * WIDTH_MULTIPLE
    images = np.full((len(lines), 1, lines[0].shape[0], canvas_width), 255, dtype=np.uint8)
    for i, line in enumerate(lines):
        images[i, 0, :, : line.shape[1]] = line
    return torch.from_numpy(images), torch.tensor(widths, dtype=torch.long)


def collate(items: Sequence[dict]) -> CropBatch:
    images, widths = pad_lines([line for item in items for line in item["lines"]])
    return CropBatch(
        images=images,
        widths=widths,
        lines_per_crop=[len(item["lines"]) for item in items],
        targets=torch.from_numpy(np.concatenate([item["target"] for item in items])),
        target_lengths=torch.tensor([len(item["target"]) for item in items], dtype=torch.long),
        texts=[item["text"] for item in items],
        ids=[item["id"] for item in items],
    )
