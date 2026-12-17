"""Stores segmented line images in one Parquet file, with the place each line was cut from."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from modivision.data.adapters.parquet_images import RawSample, decode_gray
from modivision.vision.segmentation.lines import SegmentationConfig, segment_lines

SCHEMA = pa.schema(
    [
        ("sample_id", pa.string()),
        ("line_index", pa.int32()),
        *[(name, pa.int32()) for name in ("x0", "y0", "x1", "y1", "width", "height")],
        ("png", pa.binary()),
    ]
)


def line_rows(sample: RawSample, config: SegmentationConfig | None = None) -> list[dict]:
    rows = []
    for line in segment_lines(decode_gray(sample.image_bytes), config):
        ok, png = cv2.imencode(".png", line.image)
        if not ok:
            raise RuntimeError(f"could not encode a line of {sample.sample_id}")
        box = dict(zip(("x0", "y0", "x1", "y1"), line.bbox, strict=True))
        height, width = line.image.shape
        rows.append(
            {"sample_id": sample.sample_id, "line_index": line.index, **box, "width": width, "height": height,
             "png": png.tobytes()}
        )  # fmt: skip
    return rows


def _rows_of_all(samples: Iterable[RawSample], workers: int) -> Iterator[list[dict]]:
    if workers <= 1:
        yield from map(line_rows, samples)
        return
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(line_rows, samples, chunksize=16)


def write_line_cache(samples: Iterable[RawSample], path: str | Path, workers: int = 2, progress: int = 200) -> dict:
    """Segment all samples with the default configuration and write them in input order. Returns a short summary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    crops = lines = 0
    empty: list[str] = []
    samples = list(samples)
    metadata = {"segmentation_version": SegmentationConfig().version}
    with pq.ParquetWriter(path, SCHEMA.with_metadata(metadata)) as writer:
        for sample, rows in zip(samples, _rows_of_all(samples, workers), strict=True):
            crops += 1
            lines += len(rows)
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA.with_metadata(metadata)))
            else:
                empty.append(sample.sample_id)
            if progress and crops % progress == 0:
                print(f"{crops}/{len(samples)} crops, {lines} lines", flush=True)
    return {**metadata, "crops": crops, "lines": lines, "crops_without_lines": empty}


def load_line_cache(path: str | Path) -> dict[str, list[np.ndarray]]:
    """Line images per sample, in reading order."""
    table = pq.read_table(path, columns=["sample_id", "line_index", "png"]).to_pylist()
    out: dict[str, list[np.ndarray]] = {}
    for row in sorted(table, key=lambda r: (r["sample_id"], r["line_index"])):
        image = cv2.imdecode(np.frombuffer(row["png"], np.uint8), cv2.IMREAD_GRAYSCALE)
        out.setdefault(row["sample_id"], []).append(image)
    return out
