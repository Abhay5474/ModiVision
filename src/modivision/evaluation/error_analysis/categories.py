"""Explains recognition errors by category, from the optimal alignment of reference and prediction.

Categories are assigned by rule from the two characters involved. They describe what kind of difference occurred, not
why it occurred, and they cannot tell a recognition mistake from a mistake in the reference transcription.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from modivision.evaluation.metrics.text import EditOp, align

_SHORT_LONG = {frozenset("िी"), frozenset("ुू"), frozenset("इई"), frozenset("उऊ")}
_VOWEL_SIGNS = set("ािीुूृॅेैॉोौ")
_INDEPENDENT_VOWELS = set("अआइईउऊऋऍएऐऑओऔ")
_NASAL_AND_VISARGA = set("ँंः")
_VIRAMA = "्"
_DIGITS = set("०१२३४५६७८९6")

CATEGORIES = {
    "spacing": "a word space is missing or extra; Modi writing does not show word spaces",
    "vowel_length": "short and long i or u are exchanged; Modi writing generally uses one sign for both",
    "vowel_sign": "a dependent vowel sign is wrong, missing or extra",
    "nasal_or_visarga": "an anusvara, candrabindu or visarga is wrong, missing or extra",
    "conjunct": "a virama is missing or extra, so a conjunct is split or wrongly formed",
    "independent_vowel": "an independent vowel letter is wrong, missing or extra",
    "digit": "a digit or measure sign is wrong, missing or extra",
    "consonant_substitution": "one consonant is read as another",
    "consonant_deletion": "a consonant is missing",
    "consonant_insertion": "an extra consonant was produced",
    "other": "anything else, such as a letter read as a vowel sign",
}


def categorize(op: EditOp) -> str | None:
    """Category of one alignment operation, or None for a correct character."""
    if op.op == "equal":
        return None
    present = [c for c in (op.ref, op.hyp) if c is not None]
    if " " in present:
        return "spacing"
    if op.op == "sub" and frozenset(present) in _SHORT_LONG:
        return "vowel_length"
    for members, name in (
        (_DIGITS, "digit"),
        (_VOWEL_SIGNS, "vowel_sign"),
        (_NASAL_AND_VISARGA, "nasal_or_visarga"),
        ({_VIRAMA}, "conjunct"),
        (_INDEPENDENT_VOWELS, "independent_vowel"),
    ):
        if all(c in members for c in present):
            return name
    if all("\u0915" <= c <= "\u0939" for c in present):
        return {"sub": "consonant_substitution", "del": "consonant_deletion", "ins": "consonant_insertion"}[op.op]
    return "other"


@dataclass
class ErrorSummary:
    reference_characters: int
    categories: Counter
    confusions: Counter  # (reference character, predicted character), "" for nothing
    reference_counts: Counter

    def shares(self) -> dict[str, float]:
        """Share of all errors per category, largest first."""
        total = sum(self.categories.values())
        return {k: v / total for k, v in self.categories.most_common()} if total else {}

    def contribution(self) -> dict[str, float]:
        """How much each category adds to the character error rate."""
        return {k: v / self.reference_characters for k, v in self.categories.most_common()}

    def to_dict(self, top: int = 40) -> dict:
        return {
            "reference_characters": self.reference_characters,
            "errors": sum(self.categories.values()),
            "share_of_errors": self.shares(),
            "contribution_to_cer": self.contribution(),
            "top_confusions": [
                {"reference": r, "predicted": h, "count": n, "reference_total": self.reference_counts.get(r, 0)}
                for (r, h), n in self.confusions.most_common(top)
            ],
        }


def summarize_errors(refs: Sequence[str], hyps: Sequence[str]) -> ErrorSummary:
    categories: Counter = Counter()
    confusions: Counter = Counter()
    reference_counts: Counter = Counter()
    for ref, hyp in zip(refs, hyps, strict=True):
        reference_counts.update(ref)
        for op in align(ref, hyp):
            name = categorize(op)
            if name:
                categories[name] += 1
                confusions[(op.ref or "", op.hyp or "")] += 1
    return ErrorSummary(sum(reference_counts.values()), categories, confusions, reference_counts)


def mark_differences(ref: str, hyp: str) -> list[dict]:
    """Alignment as display segments: runs of equal text and single edits, for reports and the review screen."""
    segments: list[dict] = []
    for op in align(ref, hyp):
        if op.op == "equal":
            if segments and segments[-1]["op"] == "equal":
                segments[-1]["ref"] += op.ref
                segments[-1]["hyp"] += op.hyp
            else:
                segments.append({"op": "equal", "ref": op.ref, "hyp": op.hyp})
        else:
            segments.append({"op": op.op, "ref": op.ref or "", "hyp": op.hyp or "", "category": categorize(op)})
    return segments
