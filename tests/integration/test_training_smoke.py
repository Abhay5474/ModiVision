"""End-to-end training check on a tiny toy script: the full loop must be able to learn, save, resume and reload."""

import cv2
import numpy as np
import pyarrow as pa
import pytest
import torch

from modivision.inference.decoding.ctc import DecodedText
from modivision.text.vocab import Vocabulary
from modivision.training.checkpointing.io import load_recognizer
from modivision.training.config import ExperimentConfig
from modivision.training.data import CropDataset, PixelBudgetSampler, collate, feasible
from modivision.training.loops.trainer import Trainer, decoded_text, predict

LETTERS = "कखगघ"


def draw(text: str, rng: np.random.Generator) -> np.ndarray:
    """Each letter is a distinct simple shape, so a small network can learn the toy script quickly."""
    image = np.full((32, 12 + 16 * len(text)), 255, np.uint8)
    for i, ch in enumerate(text):
        x, y = 8 + 16 * i + int(rng.integers(-1, 2)), 8 + int(rng.integers(-1, 2))
        if ch == "क":
            image[y : y + 16, x : x + 3] = 0
        elif ch == "ख":
            image[y : y + 3, x : x + 10] = 0
        elif ch == "ग":
            cv2.circle(image, (x + 5, y + 8), 5, 0, -1)
        else:
            cv2.line(image, (x, y + 16), (x + 10, y), 0, 2)
    return image


def toy_dataset(n: int, seed: int) -> CropDataset:
    """Crops of one to three lines whose transcription has no line breaks, like the real data."""
    rng = np.random.default_rng(seed)
    pngs, rows, widths, texts = [], [], [], []
    for _ in range(n):
        lines = ["".join(rng.choice(list(LETTERS), rng.integers(2, 6))) for _ in range(rng.integers(1, 4))]
        own = []
        for line in lines:
            image = draw(line, rng)
            own.append((len(pngs), image.shape[1]))
            pngs.append(cv2.imencode(".png", image)[1].tobytes())
        rows.append(np.array([r for r, _ in own]))
        widths.append(np.array([w for _, w in own]))
        texts.append("".join(lines))
    return CropDataset(
        pa.array(pngs, pa.large_binary()), rows, widths, texts, [f"toy/{i}" for i in range(n)], 32, Vocabulary()
    )


def config(**optim) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "experiment_id": "toy",
            "research_question": "does the loop learn",
            "hypothesis": "yes",
            "data": {"sources": [{"kind": "real", "path": "-"}], "line_height": 32, "max_padded_width": 4000,
                     "workers": 0},
            "model": {"stem_channels": 8, "stage_channels": [16, 24, 32], "stage_blocks": [1, 1, 1],
                      "sequence_model": "none", "dropout": 0.0},
            "optim": {"max_steps": 160, "warmup_steps": 20, "lr": 4e-3, "ema_decay": 0.9, **optim},
            "schedule": {"eval_every": 80, "log_every": 40},
            "augment": {"enabled": False},
        }
    )  # fmt: skip


@pytest.mark.slow
def test_weakly_supervised_training_learns_saves_resumes_and_reloads(tmp_path):
    train, val = toy_dataset(160, 0), toy_dataset(24, 1)
    cfg = config()
    record = Trainer(cfg, Vocabulary(), [(train, 1.0)], val, tmp_path / "run", tmp_path, {}, "cpu").fit()
    assert record["validation"]["cer"] < 0.1, "the toy script should be learned almost perfectly"
    assert record["parameters"] > 0 and record["steps"] == 160

    model, vocab, metadata = load_recognizer(tmp_path / "run" / "best.pt")
    assert metadata["experiment_id"] == "toy"
    again = predict(model, val, vocab, torch.device("cpu"))
    assert [p["sample_id"] for p in again] == val.ids
    assert all(len(p["ctc"]) == len(p["ctc_character_confidence"]) for p in again)
    stored = (tmp_path / "run" / "best_predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(stored) == len(val)

    resumed = Trainer(cfg, Vocabulary(), [(train, 1.0)], val, tmp_path / "run", tmp_path, {}, "cpu")
    assert resumed.step == 160 and resumed.best == record["validation"]["cer"]


@pytest.mark.slow
def test_attention_decoder_trains_jointly(tmp_path):
    cfg = config(max_steps=30, attention_weight=1.0, ctc_weight=0.3)
    cfg = cfg.model_copy(update={"decoder": {"dim": 32, "layers": 1, "heads": 2, "max_length": 24}})
    sources = [(toy_dataset(64, 0), 1.0)]
    record = Trainer(cfg, Vocabulary(), sources, toy_dataset(8, 1), tmp_path, tmp_path, {}, "cpu").fit()
    assert "attention_cer" in record["validation"]


def test_resume_refuses_a_changed_configuration(tmp_path):
    data = toy_dataset(16, 0)
    Trainer(config(max_steps=2), Vocabulary(), [(data, 1.0)], data, tmp_path, tmp_path, {}, "cpu").fit()
    with pytest.raises(ValueError, match="different configuration"):
        Trainer(config(max_steps=3), Vocabulary(), [(data, 1.0)], data, tmp_path, tmp_path, {}, "cpu")


def test_sampler_covers_every_crop_once_within_budget():
    data = toy_dataset(200, 2)
    sampler = PixelBudgetSampler(data, max_padded_width=900, max_crops=8, window=64)
    batches = list(sampler)
    assert sorted(i for b in batches for i in b) == list(range(200))
    for b in batches:
        lines = sum(len(data.rows[i]) for i in b)
        assert len(b) == 1 or lines * max(int(data.line_widths[i].max()) for i in b) <= 900
    sampler.set_epoch(1)
    assert list(sampler) != batches


def test_collate_pads_with_white_and_keeps_targets():
    data = toy_dataset(3, 3)
    batch = collate([data[i] for i in range(3)])
    assert batch.images.shape[0] == sum(batch.lines_per_crop) and batch.images.shape[-1] % 32 == 0
    assert int(batch.target_lengths.sum()) == len(batch.targets)
    for image, width in zip(batch.images, batch.widths, strict=True):
        assert (image[..., int(width) :] == 255).all()


def test_decoded_text_drops_redundant_spaces_and_stays_aligned():
    vocab = Vocabulary()
    ids = vocab.encode(" क  ख ")
    text, confidence = decoded_text(DecodedText(ids, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], list(range(6))), vocab)
    assert text == "क ख" and confidence == [0.2, 0.3, 0.5]


def test_feasibility_counts_doubled_symbols():
    data = toy_dataset(2, 4)
    data.targets = [np.array([1, 1, 1]), np.array([1, 2, 3])]
    data.line_widths = [np.array([16]), np.array([12])]
    assert feasible(data, 4).tolist() == [False, True]
