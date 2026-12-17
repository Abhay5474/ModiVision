# Development roadmap

Status on 17 December 2026. This file is the place to resume from after an interruption.

## Done and tested

- Text normalisation, fixed vocabulary, transcription metrics, error categories, confidence calibration.
- Recogniser (CNN, BiLSTM or transformer, CTC, optional attention decoder), GPU augmentation, crop-level training loop
  with resume, checkpoints, experiment registry, training and evaluation scripts.
- CTC greedy and beam-search decoding, forced alignment, character n-gram language model.
- Both public datasets downloaded and verified by checksum, on the laptop and on Colab.

## Started, not finished

These files were written by builders that were interrupted at 11:23. They have not been tested or reviewed.

| Area | Files | Still missing |
| --- | --- | --- |
| Data and splits | `data/acquisition`, `data/schemas`, `scripts/download_public_hf.py` | manifest, duplicate search, document groups, locked split, reports |
| Line segmentation | `vision/preprocessing/ops.py`, `vision/segmentation/*` | `lines.py`, line cache, evaluation, tests |
| Synthetic Modi | `data/synth/*` | font download, text sampler, cache builder, tests |
| Research | none | literature review, dataset catalogue, licence ledger, feasibility report |

`inference/pipeline/recognizer.py` is written against the segmentation contract and is untested until `lines.py` exists.

## Pilot (not a result)

`pilot00` ran on Colab with a throwaway line cutter and a temporary split that does not handle duplicates. Its only
purpose was to see whether crop-level CTC learns from real crops. At step 2,500 of 5,000 the character error rate on the
temporary validation crops was 0.81 and falling slowly, so learning had barely begun.

## Next steps

1. Finish line segmentation and the duplicate-aware split, then build the manifest and the line cache.
2. Finish the synthetic renderer and pretrain on it (`p01`), because the pilot shows that a cold start on real crops is slow.
3. Train `b01` (real only) and `f01` (pretrained, then real) and compare them on validation.
4. Language model decoding, attention decoder, leakage experiment.
5. API, review workspace, full-page processing, documentation.

## Waiting for the user

- MODI-HChar and MODI-HHDoc need a Mendeley login.
- A reader of Modi is needed to check the locked test set.
