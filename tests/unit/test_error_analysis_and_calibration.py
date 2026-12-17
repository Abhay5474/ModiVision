import numpy as np
import pytest

from modivision.evaluation.error_analysis.categories import CATEGORIES, categorize, mark_differences, summarize_errors
from modivision.evaluation.metrics.text import align, edit_distance
from modivision.inference.confidence.calibration import (
    Calibrator,
    character_correctness,
    expected_calibration_error,
    reliability_table,
)


@pytest.mark.parametrize(
    ("ref", "hyp", "expected"),
    [
        ("आपणा जवळ", "आपणाजवळ", "spacing"),
        ("गुरु", "गुरू", "vowel_length"),
        ("काम", "कम", "vowel_sign"),
        ("संत", "सत", "nasal_or_visarga"),
        ("पत्र", "पतर", "conjunct"),
        ("आहे", "अहे", "independent_vowel"),
        ("१२", "१३", "digit"),
        ("पत", "वत", "consonant_substitution"),
        ("पतन", "पत", "consonant_deletion"),
        ("पत", "पतन", "consonant_insertion"),
        ("का", "कत", "other"),
    ],
)
def test_single_error_categories(ref, hyp, expected):
    found = [categorize(op) for op in align(ref, hyp) if op.op != "equal"]
    assert found == [expected]
    assert expected in CATEGORIES


def test_summary_is_consistent_with_edit_distance():
    refs, hyps = ["राजश्री पंत", "गुरु"], ["राजश्रि पंतत", "गूरु"]
    s = summarize_errors(refs, hyps)
    edits = sum(edit_distance(r, h) for r, h in zip(refs, hyps, strict=True))
    assert sum(s.categories.values()) == edits
    assert sum(s.contribution().values()) == pytest.approx(edits / sum(map(len, refs)))
    assert sum(s.shares().values()) == pytest.approx(1.0)
    assert s.to_dict()["errors"] == edits


def test_marked_differences_rebuild_both_texts():
    ref, hyp = "श्रीमंत राजश्री", "श्रिमत राजश्रीी"
    segments = mark_differences(ref, hyp)
    assert "".join(s["ref"] for s in segments) == ref
    assert "".join(s["hyp"] for s in segments) == hyp


def test_character_correctness_has_one_entry_per_predicted_character():
    assert character_correctness("कखग", "कगग") == [True, False, True]
    assert len(character_correctness("कखग", "कखगघ")) == 4
    assert character_correctness("कखग", "") == []


def test_calibration_fixes_an_overconfident_model():
    rng = np.random.default_rng(0)
    confidence = rng.uniform(0.5, 1.0, 20_000)
    correct = rng.random(20_000) < confidence - 0.3  # truly 30 points worse than claimed
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.3, abs=0.02)
    calibrator = Calibrator.fit(confidence, correct)
    new_confidence, new_correct = rng.uniform(0.5, 1.0, 20_000), None
    new_correct = rng.random(20_000) < new_confidence - 0.3
    assert expected_calibration_error([calibrator(c) for c in new_confidence], new_correct) < 0.03
    values = [calibrator(c) for c in np.linspace(0, 1, 50)]
    assert values == sorted(values) and 0 <= values[0] and values[-1] <= 1


def test_calibrator_refuses_too_little_data():
    with pytest.raises(ValueError):
        Calibrator.fit([0.5] * 20, [True] * 20)


def test_reliability_table_counts_everything_once():
    table = reliability_table([0.05, 0.95, 1.0, 0.5], [False, True, True, True])
    assert sum(row["characters"] for row in table) == 4
