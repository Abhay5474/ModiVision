import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from modivision.data.deduplication.copies import compare_both, text_candidates
from modivision.data.splitting.split import PARTS, grouped_split, load_split, reach

SPLIT = Path(__file__).resolve().parents[2] / "data" / "splits" / "split-v1.json"


def scribble(seed: int, width: int = 700) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((96, width), 255, np.uint8)
    cv2.line(image, (5, 34), (width - 5, 34), 0, 4)
    for x in range(20, width - 40, 22):
        points = np.stack([x + rng.integers(0, 26, 4), 34 + np.sort(rng.integers(0, 40, 4))], 1).astype(np.int32)
        cv2.polylines(image, [points], False, 0, 4)
    return image


def test_copies_match_even_when_rescaled_and_cropped():
    original = scribble(0)
    copy = cv2.resize(original[:, 150:], None, fx=1.2, fy=1.0, interpolation=cv2.INTER_AREA)
    assert compare_both([original], [copy]).best > 0.86
    assert compare_both([original], [scribble(1)]).best < 0.86


def test_text_candidates_need_real_overlap():
    texts = {"a": "मसलत साध्य जाल्यास घेऊन जाणे", "b": "जाल्यास घेऊन जाणे प्राप्तच आहे", "c": "सरकारचे सलाहाखेरीज कांही"}
    assert set(text_candidates(texts, min_shared=3)) == {("a", "b")}


def test_grouped_split_never_leaks_copies_or_neighbours():
    numbers = list(range(1, 601))
    copies = [(i, i + 300) for i in range(10, 200, 3)]
    parts = grouped_split(numbers, copies, train_only=[(400, 450)], not_held_out={5}, block=10, blocks_per_part=4,
                          guard=2, copy_guard=1, seed=1)  # fmt: skip
    assert sorted(n for p in PARTS for n in parts[p]) == numbers
    train, held = set(parts["train"]), set(parts["val"]) | set(parts["test"])
    assert not any(abs(a - b) <= 2 for a in held for b in train)
    partner = {}
    for a, b in copies:
        partner.setdefault(a, set()).add(b)
        partner.setdefault(b, set()).add(a)
    assert not any(reach(n, partner) & train for n in held)
    assert not any(reach(n, partner) & set(parts["test"]) for n in parts["val"])


def test_locked_split_is_intact_and_tampering_is_detected(tmp_path):
    split = load_split(SPLIT)
    assert len(split.ids("val")) == 188 and len(split.ids("test")) == 195
    data = json.loads(SPLIT.read_text(encoding="utf-8"))
    data["assignments"]["train"].append(data["assignments"]["test"].pop())
    changed = tmp_path / "split.json"
    changed.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        load_split(changed)
