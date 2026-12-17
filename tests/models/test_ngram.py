import math

import numpy as np
import pytest

from modivision.inference.decoding.ctc import beam_search
from modivision.models.language.ngram import NGramLM

CORPUS = [[1, 2, 3, 1, 2, 3], [1, 2, 4], [2, 3, 1]]


def test_probabilities_sum_to_one_for_seen_and_unseen_histories():
    lm = NGramLM(order=3, vocab_size=6).fit(CORPUS)
    for history in [(0, 0), (1, 2), (5, 5), (4, 1)]:
        assert sum(lm.probability(history, s) for s in range(1, 6)) == pytest.approx(1.0)


def test_hand_computed_unigram():
    lm = NGramLM(order=1, vocab_size=4).fit([[1, 1, 2]])
    # three tokens, two types, uniform floor of 1/3
    assert lm.probability((), 1) == pytest.approx((2 + 2 / 3) / 5)
    assert lm.probability((), 3) == pytest.approx((0 + 2 / 3) / 5)


def test_prefers_observed_continuations_and_has_low_perplexity_on_training_text():
    lm = NGramLM(order=3, vocab_size=6).fit(CORPUS)
    assert lm.probability((1, 2), 3) > lm.probability((1, 2), 5)
    assert lm.perplexity(CORPUS) < lm.perplexity([[5, 4, 5, 4]])


def test_state_length_and_protocol():
    lm = NGramLM(order=3, vocab_size=6).fit(CORPUS)
    state = lm.initial_state()
    for symbol in (1, 2, 3):
        value, state = lm.score(state, symbol)
        assert value <= 0 and math.isfinite(value)
    assert state == (2, 3)


def test_save_and_load(tmp_path):
    lm = NGramLM(order=4, vocab_size=6).fit(CORPUS)
    lm.save(tmp_path / "lm.json.gz")
    again = NGramLM.load(tmp_path / "lm.json.gz")
    for history in [(0, 0, 0), (1, 2, 3), (9, 9, 9)]:
        assert again.probability(history, 1) == lm.probability(history, 1)


def test_language_model_resolves_an_ambiguous_frame():
    lm = NGramLM(order=2, vocab_size=5).fit([[1, 2]] * 20 + [[3, 4]] * 20)
    p = np.full((3, 5), 1e-4)
    p[0, 1], p[1, 0] = 1, 1
    p[2, 2], p[2, 4] = 0.45, 0.55  # vision slightly prefers 4, but 4 never follows 1
    log_probs = np.log(p / p.sum(1, keepdims=True))
    assert beam_search(log_probs)[0][0] == [1, 4]
    assert beam_search(log_probs, lm=lm, lm_weight=0.5)[0][0] == [1, 2]
