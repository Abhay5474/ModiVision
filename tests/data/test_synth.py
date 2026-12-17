from pathlib import Path

import numpy as np
import pytest

from modivision.data.synth.corpora import TextSampler
from modivision.data.synth.modi_text import devanagari_to_modi
from modivision.text.normalize import normalize_target
from modivision.text.vocab import Vocabulary

FONTS = sorted((Path(__file__).resolve().parents[2] / "data" / "raw" / "fonts").rglob("*.ttf"))


def test_letters_map_into_the_modi_block():
    for ch in "अआईकखगघचछजतथदधनपफबभमयरलवशषसहळ०१२३४५६७८९ाीूेैोौंः्":
        assert all(0x11600 <= ord(c) <= 0x1165F for c in devanagari_to_modi(ch)), ch


def test_sampler_stays_in_bounds_and_is_reproducible():
    sampler = TextSampler([["राजश्री मोरोपंत दादा गोसावी यांसी विनंती"], ["ताा मोकदम मौजे"]], [1, 1], length=(6, 30))
    lines = [sampler.sample(np.random.default_rng(i)) for i in range(200)]
    assert lines == [sampler.sample(np.random.default_rng(i)) for i in range(200)]
    assert all(0 < len(t) <= 40 and t == normalize_target(t) for t in lines)
    assert not Vocabulary().unknown_characters(lines)
    assert len(set(lines)) > 50


@pytest.mark.skipif(not FONTS, reason="fonts are not downloaded")
def test_rendering_is_reproducible_and_follows_the_image_convention():
    from modivision.data.synth.render import LineSynthesizer

    a, b = (LineSynthesizer(FONTS[:1]).render("राजश्री क्षत्रिय", np.random.default_rng(3)) for _ in range(2))
    assert a.dtype == np.uint8 and a.shape[0] == 96 and np.array_equal(a, b)
    assert a.max() == 255 and a.min() < 60
