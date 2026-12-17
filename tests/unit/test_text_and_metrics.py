import random

import pytest
from rapidfuzz.distance import Levenshtein

from modivision.evaluation.metrics.text import (
    align,
    cluster_bootstrap_ci,
    corpus_bleu,
    edit_distance,
    error_counts,
    evaluate_texts,
)
from modivision.text.normalize import (
    fold_for_modi,
    has_editorial_brackets,
    normalize_target,
    split_aksharas,
    strip_spaces,
)
from modivision.text.vocab import Vocabulary


class TestNormalize:
    def test_historical_abbreviations_survive(self):
        for word in ("पाा", "ताा", "राा", "सुाा", "प्राो", "गाो"):
            assert normalize_target(word) == word

    def test_whitespace_and_newlines_collapse(self):
        assert normalize_target(" राजश्री \n\t मोरोपंत  दादा\n") == "राजश्री मोरोपंत दादा"

    def test_colon_after_letter_is_visarga(self):
        assert normalize_target("नि:संशय न्यायत:") == "निःसंशय न्यायतः"

    def test_zero_width_and_editorial_punctuation_removed(self):
        assert normalize_target("स\u200cदब्राह्मण") == "सदब्राह्मण"
        assert normalize_target("जिन [स] भरून, आहे.") == "जिन स भरून आहे"
        assert has_editorial_brackets("जिन [स] भरून")
        assert not has_editorial_brackets("जिन भरून")

    def test_measure_signs_and_digits_untouched(self):
        assert normalize_target("चावर १σ ८6२ ।।।") == "चावर १σ ८6२ ।।।"

    def test_idempotent(self):
        text = normalize_target("नि:कंटक (रामोशी)  १३/२/४७\n")
        assert normalize_target(text) == text

    def test_folding_ignores_spacing_and_vowel_length_only(self):
        assert fold_for_modi("गुरूवासरी") == fold_for_modi("गुरु वासरि")
        assert fold_for_modi("पत्र") != fold_for_modi("पात्र")

    def test_aksharas(self):
        assert split_aksharas("क्षत्रिय") == ["क्ष", "त्रि", "य"]
        assert split_aksharas("आहे ते") == ["आ", "हे", " ", "ते"]
        assert split_aksharas("पाा") == ["पाा"]
        for text in ("श्रीमंत राजश्री", "विज्ञः १σ"):
            assert "".join(split_aksharas(text)) == text


class TestVocabulary:
    def test_roundtrip_and_layout(self):
        v = Vocabulary()
        text = "श्रीमंत राजश्री १२१६ σ"
        assert v.decode(v.encode(text)) == text
        assert min(v.encode(v.characters)) == 1 and max(v.encode(v.characters)) == v.ctc_size - 1
        assert len({v.blank, v.bos, v.eos, v.pad}) == 4
        assert v.decoder_size == v.pad + 1

    def test_unknown_character_is_an_error(self):
        with pytest.raises(KeyError, match="U\\+0041"):
            Vocabulary().encode("A")


class TestMetrics:
    def test_edit_distance_matches_independent_library(self):
        rng = random.Random(0)
        for _ in range(400):
            a = "".join(rng.choices("कखगघ ", k=rng.randint(0, 25)))
            b = "".join(rng.choices("कखगघ ", k=rng.randint(0, 25)))
            assert edit_distance(a, b) == Levenshtein.distance(a, b)

    def test_alignment_is_optimal_and_reconstructs_both_sides(self):
        rng = random.Random(1)
        for _ in range(100):
            a = "".join(rng.choices("कखग", k=rng.randint(0, 15)))
            b = "".join(rng.choices("कखग", k=rng.randint(0, 15)))
            ops = align(a, b)
            assert sum(o.op != "equal" for o in ops) == edit_distance(a, b)
            assert "".join(o.ref for o in ops if o.ref is not None) == a
            assert "".join(o.hyp for o in ops if o.hyp is not None) == b

    def test_hand_computed_rates(self):
        counts = error_counts("राजश्री पंत", "राजश्रि पंत")
        assert (counts["cer"].edits, counts["cer"].length) == (1, 11)
        assert counts["cer_folded"].edits == 0
        assert counts["wer"].rate == 0.5

    def test_space_errors_only_affect_space_aware_metrics(self):
        m = evaluate_texts(["आपणा जवळ"], ["आपणाजवळ"])
        assert m.cer == pytest.approx(1 / 8)  # आ प ण ा space ज व ळ
        assert m.cer_nospace == 0.0
        assert m.exact_match == 0.0

    def test_micro_average(self):
        m = evaluate_texts(["कककककककककक", "ख"], ["कककककककककक", "ग"])
        assert m.cer == pytest.approx(1 / 11)
        assert m.exact_match == 0.5

    def test_empty_hypothesis_and_empty_input(self):
        assert evaluate_texts(["कख"], [""]).cer == 1.0
        with pytest.raises(ValueError):
            evaluate_texts([], [])

    def test_bleu(self):
        ref = "राजश्री मोरोपंत दादा गोसावी यांसी"
        assert corpus_bleu([ref], [ref]) == pytest.approx(100.0)
        assert corpus_bleu([ref], ["काही नाही"]) == 0.0
        assert corpus_bleu([ref], ["राजश्री मोरोपंत दादा गोसावी"]) == pytest.approx(100 * 2.718281828 ** (1 - 5 / 4))

    def test_cluster_bootstrap_contains_point_estimate(self):
        refs = ["कखगघ"] * 30
        hyps = ["कखगघ" if i % 3 else "कखगग" for i in range(30)]
        lo, hi = cluster_bootstrap_ci(refs, hyps, [f"g{i // 3}" for i in range(30)])
        assert lo <= evaluate_texts(refs, hyps).cer <= hi

    def test_strip_spaces(self):
        assert strip_spaces(" क ख\n") == "कख"
