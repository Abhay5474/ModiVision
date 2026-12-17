"""The row format of the sample manifest."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from modivision.text.normalize import NORMALIZATION_VERSION, normalize_target

MANIFEST_VERSION = "samples_v1"

SAMPLE_ID_PATTERN = r"^(modetrans/[1-9]\d*|synthmode/[1-9]\d*/image[12])$"
_HEX64 = r"^[0-9a-f]{64}$"
_FLAG = re.compile(r"^[a-z][a-z0-9_]*$")

# What each quality flag means. Detectors and reviewers may only use names listed here.
QUALITY_FLAGS: dict[str, str] = {
    "editorial_brackets": "The label contains round or square brackets, which are often a transcriber's own addition.",
    "non_modi_script": "The writing is mainly in another script (Devanagari or Latin), not Modi.",
    "mixed_script": "Modi writing together with a readable amount of Devanagari or Latin writing.",
    "signature_or_stamp": "The crop contains a signature, flourish, seal or archive stamp besides running text.",
    "heavy_noise": "Speckle, dark background or bleed-through covers much of the crop.",
    "suspicious_text_length": "The label is far too long or far too short for the amount of writing in the crop.",
    "label_mismatch": "The label clearly belongs to other writing than what the crop shows.",
    "label_partial": "The label leaves out, or adds, at least one whole text line compared with the crop.",
    "very_short_text": "The label has fewer than 12 characters without spaces.",
    "tabular_layout": "Accounts, lists or columns, so reading order is not simply top to bottom lines.",
    "deleted_text": "Writing that the scribe struck through or smeared out.",
    "cut_off_writing": "Text lines are cut by the crop border, so parts of the labelled text may be missing.",
    "text_unreadable_when_rendered": "Synthetic only: the rendered text is clipped or squeezed beyond reading.",
}


class SampleRecord(BaseModel):
    """One image with its transcription. Field order is the column order of the manifest file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_id: str = Field(pattern=SAMPLE_ID_PATTERN)
    dataset_name: Literal["modetrans", "synthmode"]
    dataset_version: str = Field(min_length=7, description="commit hash of the dataset repository")
    source_url: str = Field(pattern=r"^https://")
    downloaded_at: str = Field(pattern=r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", description="UTC")
    source_file: str = Field(min_length=1, description="raw file that holds the image bytes")
    source_row: int = Field(ge=0)
    file_sha256: str = Field(pattern=_HEX64, description="hash of the encoded image bytes")
    perceptual_hash: str = Field(pattern=r"^[0-9a-f]{16}$", description="64-bit DCT hash of the image")
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    document_id: str | None = Field(description="estimated document run, not a publisher's label")
    writer_id: str | None = Field(description="always empty: no source names the writers")
    parent_sample_id: str | None = Field(description="for synthetic images, the real sample whose text was rendered")
    image_path: str = Field(min_length=1, description="file inside the raw data root, then #row=...&column=...")
    annotation_path: str | None
    annotation_level: Literal["character", "word", "line", "region", "page"]
    raw_text: str = Field(min_length=1)
    target_text: str = Field(min_length=1)
    normalization_version: str
    script: Literal["Modi", "Deva", "Latn"] = Field(description="ISO 15924 code of the writing in the image")
    language: str = Field(pattern=r"^[a-z]{2,3}$", description="ISO 639 code")
    font_name: str | None
    synthetic_or_real: Literal["synthetic", "real"]
    licence: str
    usage_restrictions: str
    split_group_id: str = Field(pattern=r"^g\d{4}$")
    quality_flags: list[str]
    reviewer_status: Literal["unreviewed", "ai_visual_review", "expert_reviewed"]

    @field_validator("quality_flags")
    @classmethod
    def _known_flags(cls, flags: list[str]) -> list[str]:
        unknown = [f for f in flags if f not in QUALITY_FLAGS]
        if unknown:
            raise ValueError(f"unknown quality flags {unknown}")
        if len(set(flags)) != len(flags):
            raise ValueError("a quality flag is listed twice")
        return sorted(flags)

    @model_validator(mode="after")
    def _consistent(self) -> SampleRecord:
        if not self.sample_id.startswith(self.dataset_name + "/"):
            raise ValueError("sample_id does not belong to dataset_name")
        if self.normalization_version != NORMALIZATION_VERSION or self.target_text != normalize_target(self.raw_text):
            raise ValueError("target_text is not normalize_target(raw_text) of the current normalisation version")
        synthetic = self.dataset_name == "synthmode"
        if synthetic != (self.synthetic_or_real == "synthetic"):
            raise ValueError("synthetic_or_real contradicts dataset_name")
        if synthetic != (self.font_name is not None) or synthetic != (self.parent_sample_id is not None):
            raise ValueError("font_name and parent_sample_id are set for synthetic images, and only for them")
        if synthetic and sample_number(self.parent_sample_id) != sample_number(self.sample_id):
            raise ValueError("a synthetic image must point to the real sample with the same number")
        return self


MANIFEST_COLUMNS: tuple[str, ...] = tuple(SampleRecord.model_fields)


def sample_number(sample_id: str) -> int:
    """The publisher's file number, shared by a real crop and the two synthetic images of its text."""
    return int(sample_id.split("/")[1])


def validate_manifest(records: Iterable[SampleRecord]) -> list[SampleRecord]:
    """Checks that need the whole manifest: unique ids, complete parents, and one split group per file number."""
    rows = list(records)
    by_id = {r.sample_id: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("sample ids are not unique")
    for row in rows:
        if row.parent_sample_id is not None:
            parent = by_id.get(row.parent_sample_id)
            if parent is None:
                raise ValueError(f"{row.sample_id}: parent {row.parent_sample_id} is missing")
            if parent.split_group_id != row.split_group_id or parent.raw_text != row.raw_text:
                raise ValueError(f"{row.sample_id}: split group or text differs from its parent")
    return rows


def flag_counts(records: Sequence[SampleRecord]) -> dict[str, int]:
    counts = {name: 0 for name in QUALITY_FLAGS}
    for row in records:
        for flag in row.quality_flags:
            counts[flag] += 1
    return {name: n for name, n in counts.items() if n}
