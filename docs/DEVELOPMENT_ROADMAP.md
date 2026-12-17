# Development roadmap

Status on 17 December 2026. This file is the place to resume from after an interruption.

## Done and tested

- Text rules, fixed vocabulary, metrics, error categories, confidence calibration.
- Recogniser, GPU augmentation, crop-level training loop with resume, checkpoints, registry, evaluation script.
- CTC greedy and beam-search decoding, forced alignment, character n-gram language model.
- Line segmentation (`lines-v1`). Line counts are right on 79 of 80 tuning crops and 77 of 80 held-out crops. The reference
  counts come from AI visual review, not from an expert. All 2,043 crops yield lines, 5,929 in total.
- Copy detection: 210 pairs of crops show the same writing. Candidates come from text overlap only, so copies whose two
  transcriptions differ strongly may be missed.
- Locked split `split-v1`: 1,390 train, 188 validation, 195 test, 270 excluded. No known copy crosses the parts.
- Synthetic Modi lines drawn with a virtual pen along the centre lines of two fonts.

## Findings so far

- With a random 80/10/10 split, on average 11% of test crops have a copy in train (7 to 16% over 20 seeds), and 96% have a
  neighbouring file number in train. Neighbours usually share document and hand.
- The publisher resized every crop to 1268 x 463 regardless of its shape, so letters in one-line crops are stretched about
  three times as much as in five-line crops. Height and width are therefore normalised separately.
- The pilot without pretraining reached only 0.76 character error rate and did not learn to read. It used a throwaway line
  cutter and a temporary split, so it is not a result.

## Next steps

1. Train, when a GPU is available. Open `notebooks/colab_train.ipynb` in Colab with a T4 GPU and choose Run all. It calls
   `scripts/pipeline.py` and saves to the `ModiVision` folder on Google Drive. `notebooks/kaggle_train.ipynb` does the same
   on Kaggle. Neither notebook has run on its platform yet. On 17 December 2026 the free Colab GPU allowance was used up
   and the Kaggle account was too new to run notebooks. Rendering of the 50,000 synthetic lines was started on a Colab CPU;
   finished parts are in `ModiVision/processed/synth-v1` on Google Drive.
2. Experiments: `b01` (real only), `p01` (synthetic only), `f01` (p01, then real). Compare them on validation.
3. Language model decoding, attention decoder, leakage experiment, confidence calibration.
4. Full-page processing, API, review workspace.
5. Research documents: literature review, dataset catalogue, licence ledger, model card.

## Waiting for the user

- Run the Colab notebook when the GPU is available, then report back.
- MODI-HChar and MODI-HHDoc need a Mendeley login.
- A reader of Modi is needed to check the locked test set.
