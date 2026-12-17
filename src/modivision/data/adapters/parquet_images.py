"""Readers for the MoDeTrans and SynthMoDe parquet files.

The parquet files are the immutable raw source. Readers never write to them and hand back the original encoded image
bytes, so hashes always refer to what the publisher distributed.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

MODETRANS_REVISION = "6c93ec5d5f8ef223e2d7d5f4d2af1cbc3fff75cb"
SYNTHMODE_REVISION = "64af340d6bfbda2afed183ee8736f79756ba4421"
MODETRANS_SHA256 = "b51ea5f49fd50d094fd878793f4de539c0ecd64c0bd1b65ebe39af27b14868ec"
SYNTHMODE_SHA256 = "b790b40328402a352a1f71c7227e575e1f6a10930e8e6f865e6c98399969acc0"
PARQUET_NAME = "train-00000-of-00001.parquet"


@dataclass(frozen=True)
class RawSample:
    sample_id: str  # "modetrans/783" or "synthmode/783/image1"
    number: int  # the integer in the publisher's file name
    row: int  # row index inside the parquet file
    image_bytes: bytes
    raw_text: str


def decode_gray(image_bytes: bytes) -> np.ndarray:
    """Decode to a uint8 grayscale array of shape (height, width). Dark ink, light background."""
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("image bytes could not be decoded")
    return image


def iter_modetrans(parquet_path: str | Path) -> Iterator[RawSample]:
    """Yield the 2,043 real samples in file order."""
    row = 0
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=64):
        for item in batch.to_pylist():
            number = int(item["filename"].rsplit(".", 1)[0])
            yield RawSample(f"modetrans/{number}", number, row, item["image"]["bytes"], item["text"])
            row += 1


def iter_synthmode(parquet_path: str | Path) -> Iterator[RawSample]:
    """Yield both font renderings of every text. They share number and text with the MoDeTrans row they came from."""
    row = 0
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=64):
        for item in batch.to_pylist():
            number = int(item["filename"].rsplit(".", 1)[0])
            for column in ("image1", "image2"):
                yield RawSample(f"synthmode/{number}/{column}", number, row, item[column]["bytes"], item["text"])
            row += 1
