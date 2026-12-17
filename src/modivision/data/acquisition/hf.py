"""Download the two public Hugging Face parquet files at pinned revisions.

Only the standard library is used for the transfer, so the same code runs on a fresh Colab machine. A file is accepted
only if its SHA-256 equals the pinned value. A file that is already on disk but does not verify is never overwritten,
because it may be somebody's modified or partial copy; the caller has to move it away first.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from modivision.data.adapters.parquet_images import (
    MODETRANS_REVISION,
    MODETRANS_SHA256,
    PARQUET_NAME,
    SYNTHMODE_REVISION,
    SYNTHMODE_SHA256,
)

USER_AGENT = "dataset-downloader/1.0"
_CHUNK = 1 << 20


class IntegrityError(RuntimeError):
    """A file does not have the expected SHA-256 hash."""


@dataclass(frozen=True)
class RemoteParquet:
    name: str  # folder under the raw data root, and the prefix of every sample id
    repo_id: str
    revision: str
    sha256: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo_id}/resolve/{self.revision}/data/{PARQUET_NAME}"

    @property
    def page_url(self) -> str:
        return f"https://huggingface.co/datasets/{self.repo_id}"


MODETRANS = RemoteParquet("modetrans", "historyHulk/MoDeTrans", MODETRANS_REVISION, MODETRANS_SHA256)
SYNTHMODE = RemoteParquet("synthmode", "historyHulk/SynthMoDe", SYNTHMODE_REVISION, SYNTHMODE_SHA256)
PUBLIC_DATASETS = (MODETRANS, SYNTHMODE)


@dataclass(frozen=True)
class Receipt:
    """Provenance of one raw file. ``obtained_at_source`` says how the time was established."""

    dataset_name: str
    url: str
    revision: str
    sha256: str
    size_bytes: int
    file_name: str
    obtained_at_utc: str
    obtained_at_source: str  # "download" or "file_modification_time"
    verified_at_utc: str


def utc_text(timestamp: float | None = None) -> str:
    moment = datetime.now(UTC) if timestamp is None else datetime.fromtimestamp(timestamp, UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _open_url(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=60)


def _transfer(url: str, destination: Path, opener: Callable[[str], object]) -> str:
    """Stream ``url`` into ``destination`` and return the SHA-256 of what was written."""
    digest = hashlib.sha256()
    with opener(url) as response, open(destination, "wb") as handle:
        while chunk := response.read(_CHUNK):
            digest.update(chunk)
            handle.write(chunk)
    return digest.hexdigest()


def fetch(
    remote: RemoteParquet,
    raw_root: str | Path,
    receipt_dir: str | Path,
    *,
    attempts: int = 3,
    opener: Callable[[str], object] = _open_url,
    log: Callable[[str], None] = print,
) -> Receipt:
    """Make sure ``raw_root/<name>/<parquet>`` exists and verifies, then write a receipt.

    Raises :class:`IntegrityError` if a file is already there with another hash, or if the download does not match the
    pinned hash. In both cases nothing that was on disk before is changed.
    """
    target = Path(raw_root) / remote.name / PARQUET_NAME
    if target.exists():
        found = sha256_file(target)
        if found != remote.sha256:
            raise IntegrityError(
                f"{target} exists but its SHA-256 is {found}, expected {remote.sha256}. "
                "It was left untouched. Move it away to download a fresh copy."
            )
        log(f"{remote.name}: already present and verified")
        return _write_receipt(remote, target, receipt_dir, downloaded=False)

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{PARQUET_NAME}.{os.getpid()}.part")
    try:
        for attempt in range(1, attempts + 1):
            try:
                log(f"{remote.name}: downloading {remote.url}")
                found = _transfer(remote.url, partial, opener)
                break
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt == attempts:
                    raise
                log(f"{remote.name}: attempt {attempt} failed ({error}); retrying")
                time.sleep(2.0**attempt)
        if found != remote.sha256:
            raise IntegrityError(f"download of {remote.url} has SHA-256 {found}, expected {remote.sha256}")
        if target.exists():
            raise IntegrityError(f"{target} appeared during the download; it was left untouched")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    log(f"{remote.name}: downloaded and verified")
    return _write_receipt(remote, target, receipt_dir, downloaded=True)


def receipt_path(receipt_dir: str | Path, name: str) -> Path:
    return Path(receipt_dir) / f"source_{name}.json"


def _write_receipt(remote: RemoteParquet, target: Path, receipt_dir: str | Path, *, downloaded: bool) -> Receipt:
    path = receipt_path(receipt_dir, remote.name)
    info = target.stat()
    obtained, source = utc_text(), "download"
    if not downloaded:
        previous = read_receipt(path) if path.exists() else None
        if previous is not None and previous.sha256 == remote.sha256:
            obtained, source = previous.obtained_at_utc, previous.obtained_at_source
        else:
            obtained, source = utc_text(info.st_mtime), "file_modification_time"
    receipt = Receipt(
        dataset_name=remote.name,
        url=remote.url,
        revision=remote.revision,
        sha256=remote.sha256,
        size_bytes=info.st_size,
        file_name=target.name,
        obtained_at_utc=obtained,
        obtained_at_source=source,
        verified_at_utc=utc_text(),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
    return receipt


def read_receipt(path: str | Path) -> Receipt:
    return Receipt(**json.loads(Path(path).read_text(encoding="utf-8")))
