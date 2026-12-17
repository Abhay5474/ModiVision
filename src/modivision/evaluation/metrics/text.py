"""Transcription metrics, implemented transparently and tested against an independent library.

Every function expects text that already went through ``normalize_target``. Corpus rates are micro-averaged: total
edits divided by total reference length. Rates can exceed 1.0 when a hypothesis is much longer than its reference.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from modivision.text.normalize import fold_for_modi, split_aksharas, strip_spaces


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Levenshtein distance between two sequences of hashable items."""
    if len(ref) == 0 or len(hyp) == 0:
        return max(len(ref), len(hyp))
    ids: dict = {}
    r = np.fromiter((ids.setdefault(x, len(ids)) for x in ref), dtype=np.int64, count=len(ref))
    h = np.fromiter((ids.setdefault(x, len(ids)) for x in hyp), dtype=np.int64, count=len(hyp))
    offsets = np.arange(len(h) + 1)
    row = offsets.copy()
    for i, symbol in enumerate(r, start=1):
        new = np.empty_like(row)
        new[0] = i
        new[1:] = np.minimum(row[1:] + 1, row[:-1] + (h != symbol))
        # Insertions depend on the cell to the left; a running minimum resolves that dependency exactly.
        row = np.minimum.accumulate(new - offsets) + offsets
    return int(row[-1])


@dataclass(frozen=True)
class EditOp:
    op: str  # "equal", "sub", "del" (missing from hypothesis) or "ins" (extra in hypothesis)
    ref: object | None
    hyp: object | None
    ref_pos: int
    hyp_pos: int


def align(ref: Sequence, hyp: Sequence) -> list[EditOp]:
    """One optimal alignment as a list of operations in reading order."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops: list[EditOp] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            same = ref[i - 1] == hyp[j - 1]
            ops.append(EditOp("equal" if same else "sub", ref[i - 1], hyp[j - 1], i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(EditOp("del", ref[i - 1], None, i - 1, j))
            i -= 1
        else:
            ops.append(EditOp("ins", None, hyp[j - 1], i, j - 1))
            j -= 1
    return ops[::-1]


@dataclass(frozen=True)
class ErrorCount:
    edits: int
    length: int

    @property
    def rate(self) -> float:
        return self.edits / self.length if self.length else float("nan")


def _tokenize_cer(text: str) -> Sequence:
    return text


TOKENIZERS: dict[str, Callable[[str], Sequence]] = {
    "cer": _tokenize_cer,
    "cer_nospace": strip_spaces,
    "cer_folded": fold_for_modi,
    "aer_nospace": lambda t: split_aksharas(strip_spaces(t)),
    "wer": str.split,
}


def error_counts(ref: str, hyp: str) -> dict[str, ErrorCount]:
    """Edit counts of one sample under every tokenisation in :data:`TOKENIZERS`."""
    out = {}
    for name, tok in TOKENIZERS.items():
        r, h = tok(ref), tok(hyp)
        out[name] = ErrorCount(edit_distance(r, h), len(r))
    return out


def corpus_bleu(refs: Sequence[str], hyps: Sequence[str], max_n: int = 4) -> float:
    """Unsmoothed corpus BLEU (Papineni et al., 2002) on whitespace tokens, scaled 0-100.

    Provided only as a rough point of contact with published MoDeTrans results, whose exact BLEU variant and data split
    are not specified well enough for a direct comparison.
    """
    matches, totals = [0] * max_n, [0] * max_n
    ref_len = hyp_len = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        r, h = ref.split(), hyp.split()
        ref_len += len(r)
        hyp_len += len(h)
        for n in range(1, max_n + 1):
            rc = Counter(tuple(r[i : i + n]) for i in range(len(r) - n + 1))
            hc = Counter(tuple(h[i : i + n]) for i in range(len(h) - n + 1))
            matches[n - 1] += sum((rc & hc).values())
            totals[n - 1] += sum(hc.values())
    if hyp_len == 0 or min(matches) == 0:
        return 0.0
    log_precision = sum(math.log(m / t) for m, t in zip(matches, totals, strict=True)) / max_n
    brevity = min(0.0, 1.0 - ref_len / hyp_len)
    return 100.0 * math.exp(log_precision + brevity)


@dataclass(frozen=True)
class TextMetrics:
    n_samples: int
    cer: float
    cer_nospace: float
    cer_folded: float
    aer_nospace: float
    wer: float
    exact_match: float
    mean_similarity: float
    bleu4: float

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_texts(refs: Sequence[str], hyps: Sequence[str]) -> TextMetrics:
    """All corpus-level metrics for parallel lists of references and hypotheses."""
    if len(refs) != len(hyps):
        raise ValueError(f"got {len(refs)} references and {len(hyps)} hypotheses")
    if not refs:
        raise ValueError("no samples to evaluate")
    per_sample = [error_counts(r, h) for r, h in zip(refs, hyps, strict=True)]
    rate = {
        name: sum(s[name].edits for s in per_sample) / max(1, sum(s[name].length for s in per_sample))
        for name in TOKENIZERS
    }
    similarity = [
        1.0 - s["cer"].edits / max(1, len(r), len(h)) for s, r, h in zip(per_sample, refs, hyps, strict=True)
    ]
    return TextMetrics(
        n_samples=len(refs),
        exact_match=sum(r == h for r, h in zip(refs, hyps, strict=True)) / len(refs),
        mean_similarity=float(np.mean(similarity)),
        bleu4=corpus_bleu(refs, hyps),
        **rate,
    )


def cluster_bootstrap_ci(
    refs: Sequence[str],
    hyps: Sequence[str],
    groups: Sequence[str],
    metric: str = "cer",
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval that resamples whole document groups, not single samples.

    Samples from one document share a writer and page condition, so resampling them independently would make the
    interval too narrow.
    """
    if not len(refs) == len(hyps) == len(groups):
        raise ValueError("refs, hyps and groups must have the same length")
    names = sorted(set(groups))
    position = {g: i for i, g in enumerate(names)}
    edits, lengths = np.zeros(len(names)), np.zeros(len(names))
    tok = TOKENIZERS[metric]
    for ref, hyp, g in zip(refs, hyps, groups, strict=True):
        r, h = tok(ref), tok(hyp)
        edits[position[g]] += edit_distance(r, h)
        lengths[position[g]] += len(r)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(names), size=(n_resamples, len(names)))
    rates = edits[picks].sum(1) / np.maximum(lengths[picks].sum(1), 1)
    tail = (1.0 - confidence) / 2
    return float(np.quantile(rates, tail)), float(np.quantile(rates, 1 - tail))
