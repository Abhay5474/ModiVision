# Project architecture

ModiVision turns images of historical handwritten Modi script into Devanagari Marathi text, using models trained in
this repository. This document describes how the parts fit together and the contracts between them. The project scope
and research rules come from `ModiVision_Research_Project_Blueprint_for_Claude_Code.docx`.

## What the data looks like

These facts were measured on the downloaded files on 17 December 2026 and drive most design decisions.

| Fact | Consequence |
| --- | --- |
| MoDeTrans has 2,043 real crops, all exactly 1268 x 463 pixels, already binarised by the publisher. | There is no grayscale original to restore. Letter size varies a lot between crops. |
| A crop holds about 1 to 7 text lines, but its transcription is one string. Newlines in the text do not match image lines. | There are no line-level labels. The recogniser must learn from crop-level text. |
| Modi is written without spaces between words; the transcriptions contain spaces. | Word boundaries must be inferred. Error rates are reported with and without spaces. |
| Words are split across image lines at any point, with no hyphen. | Line texts must be joined without inserting a space. |
| Neighbouring file numbers usually come from the same document and hand. | A random split leaks writers and documents. |
| Some passages appear two or three times under different file numbers, cropped and cleaned differently and transcribed separately (for example 795 and 1054, 783 and 1887, 717 and 1998). | Copies must stay in one split group. They also let us measure how much two transcribers disagree. |
| A few crops are not Modi at all (for example 591 is Devanagari) or carry modern text. | They need quality flags. |
| Labels contain doubled vowel signs such as `पाा` and `ताा`. | These are genuine historical abbreviations and must never be normalised away. |
| SynthMoDe images (1000 x 128, two fonts) show visible halants where joined letters belong. | They are a weak imitation of handwriting. We also render our own lines with proper shaping. |

## Data flow

```
raw parquet (read-only)
   |  data/adapters
   v
sample manifest  --->  duplicate and document analysis  --->  locked splits
   |
   |  vision/preprocessing, vision/segmentation
   v
line cache (one fixed-height image per text line, with its box in the original crop)
   |                                        synthetic lines (data/synth)
   v                                              v
recogniser: CNN encoder -> sequence model -> CTC head (+ optional attention decoder)
   |      per-line outputs are joined in reading order; the loss is computed against the whole crop text
   v
decoding: greedy or beam search, optional character language model
   v
raw prediction, optional corrected prediction (always stored separately), confidence
   v
evaluation and error analysis; API and web workspace
```

The key training idea is weak supervision at crop level. Each line image is encoded on its own, the per-line output
sequences are concatenated in reading order, and one CTC loss is computed against the full crop transcription. No line
labels are needed, and at inference the same network reads single lines. Once a model is trained, forced alignment
yields line-level transcriptions for later stages.

## Shared conventions

- Images are `uint8` NumPy arrays of shape `(height, width)`, dark ink (0) on light background (255).
- Boxes are `(x0, y0, x1, y1)` in original image pixels, end-exclusive.
- `sample_id` is `modetrans/<number>` or `synthmode/<number>/<image1|image2>`, where `<number>` is the publisher's file name.
- `raw_text` is never changed. `target_text` is `normalize_target(raw_text)` from `modivision.text.normalize`.
- Randomness always comes from an explicit seed or `numpy.random.Generator`.
- Every derived file records the versions it was built from: dataset revision, normalisation, segmentation, split and vocabulary.
- Paths come from configuration or arguments. Nothing in `src/` hardcodes a machine path.
- Validation data is for decisions. The test split is evaluated only when a model and its decoding settings are final.

## Module contracts

### `modivision.text`

`normalize_target`, `strip_spaces`, `fold_for_modi`, `split_aksharas` and the fixed `Vocabulary` (index 0 is the CTC blank).

### `modivision.data.adapters.parquet_images`

`iter_modetrans(path)` and `iter_synthmode(path)` yield `RawSample(sample_id, number, row, image_bytes, raw_text)`.
`decode_gray(bytes)` returns the image array.

### `modivision.data` manifest and splits

`data/manifests/samples_v1.parquet`, one row per image, validated by a Pydantic model in `modivision.data.schemas`. Columns:
`sample_id, dataset_name, dataset_version, source_url, downloaded_at, source_file, source_row, file_sha256, perceptual_hash,
width, height, document_id, writer_id, parent_sample_id, image_path, annotation_path, annotation_level, raw_text,
target_text, normalization_version, script, language, font_name, synthetic_or_real, licence, usage_restrictions,
split_group_id, quality_flags, reviewer_status`.

`data/splits/<split_version>.json`:

```json
{
  "split_version": "split-v1",
  "manifest_version": "samples_v1",
  "method": "...", "seed": 0, "parameters": {},
  "assignments": {"train": ["modetrans/1"], "val": [], "test": [], "excluded": []},
  "groups": {"modetrans/1": "g0001"},
  "assignments_sha256": "..."
}
```

Lists hold real sample ids only. A SynthMoDe image always follows the split of the MoDeTrans row with the same number.
`modivision.data.splitting.load_split(path)` returns a validated `Split` object with `.ids(name)` and `.group_of(sample_id)`.

### `modivision.vision.segmentation.lines`

```python
@dataclass(frozen=True)
class SegmentationConfig: ...            # all tunable parameters, with a `version` string

@dataclass(frozen=True)
class TextLine:
    index: int                           # reading order, 0-based
    bbox: tuple[int, int, int, int]      # in original image pixels
    polygon: list[tuple[int, int]]       # outline in original image pixels
    image: np.ndarray                    # uint8, height == config.line_height, ink of other lines removed

def segment_lines(gray: np.ndarray, config: SegmentationConfig = SegmentationConfig()) -> list[TextLine]
```

Line images are scaled so that letters have a similar size across writers, keep their aspect ratio, and have variable width.
The default height is 96 pixels.

### Line cache

`data/processed/<segmentation version>/lines.parquet` with columns `sample_id, line_index, x0, y0, x1, y1, width, height, png`.
`modivision.data.line_cache` provides `write_line_cache(...)` and `load_line_cache(path) -> dict[str, list[np.ndarray]]`.

### `modivision.data.synth`

```python
def devanagari_to_modi(text: str) -> str                      # Unicode letter mapping, U+11600 block

class LineSynthesizer:
    def __init__(self, fonts: Sequence[Path], config: SynthConfig): ...
    def render(self, text: str, rng: np.random.Generator) -> np.ndarray   # same image convention as TextLine.image
```

Text is shaped with HarfBuzz so that conjuncts join properly, and rendered without word spaces most of the time.

### `modivision.models`, `modivision.training`, `modivision.inference`

A recogniser takes a padded batch of line images and their widths and returns per-line log-probabilities and lengths.
Training code joins the lines of each crop before the loss. Checkpoints are single files that hold weights, model
configuration, vocabulary version, split version, code fingerprint and metrics, so a checkpoint can be served without
any other file.
