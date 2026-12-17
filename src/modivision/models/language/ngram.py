"""Character n-gram language model with interpolated Witten-Bell smoothing.

Used only to rank alternatives during beam search. It is trained on text that the caller provides, so it is the caller's
job to pass training transcriptions only: scoring with text from the validation or test documents would leak labels.
"""

from __future__ import annotations

import gzip
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

BOS = 0  # the CTC blank never occurs in text, so its index can mark the start of a sequence


class NGramLM:
    """P(c | h) = (count(h, c) + types(h) * P(c | shorter h)) / (count(h) + types(h))."""

    def __init__(self, order: int, vocab_size: int) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order, self.vocab_size = order, vocab_size
        # history tuple -> [total count, {symbol: count}]
        self.counts: dict[tuple[int, ...], list] = {}
        self._cache: dict[tuple[tuple[int, ...], int], float] = {}

    def fit(self, sequences: Iterable[Sequence[int]], weight: float = 1.0) -> NGramLM:
        """Add counts. Calling it again with another corpus and weight gives a count-mixed model."""
        counts, order = self.counts, self.order
        for sequence in sequences:
            padded = [BOS] * (order - 1) + list(sequence)
            for i in range(order - 1, len(padded)):
                symbol = padded[i]
                for n in range(order):
                    entry = counts.setdefault(tuple(padded[i - n : i]), [0.0, {}])
                    entry[0] += weight
                    entry[1][symbol] = entry[1].get(symbol, 0.0) + weight
        self._cache.clear()
        return self

    def prune(self, min_count: float) -> NGramLM:
        """Drop histories of two or more symbols that were seen fewer than ``min_count`` times."""
        self.counts = {h: e for h, e in self.counts.items() if len(h) < 2 or e[0] >= min_count}
        self._cache.clear()
        return self

    def probability(self, history: tuple[int, ...], symbol: int) -> float:
        key = (history, symbol)
        if key in self._cache:
            return self._cache[key]
        lower = self.probability(history[1:], symbol) if history else 1.0 / (self.vocab_size - 1)
        entry = self.counts.get(history)
        if entry is None:
            value = lower
        else:
            total, followers = entry
            types = len(followers)
            value = (followers.get(symbol, 0.0) + types * lower) / (total + types)
        if len(self._cache) > 2_000_000:
            self._cache.clear()
        self._cache[key] = value
        return value

    # ---- CharacterLM protocol used by beam search

    def initial_state(self) -> tuple[int, ...]:
        return (BOS,) * (self.order - 1)

    def score(self, state: tuple[int, ...], symbol: int) -> tuple[float, tuple[int, ...]]:
        return math.log(self.probability(state, symbol)), (*state, symbol)[1:] if self.order > 1 else ()

    def perplexity(self, sequences: Iterable[Sequence[int]]) -> float:
        total, n = 0.0, 0
        for sequence in sequences:
            state = self.initial_state()
            for symbol in sequence:
                step, state = self.score(state, symbol)
                total += step
                n += 1
        return math.exp(-total / n) if n else float("nan")

    # ---- persistence

    def save(self, path: str | Path) -> None:
        data = {
            "format": "modivision-ngram-v1",
            "order": self.order,
            "vocab_size": self.vocab_size,
            "counts": [[list(h), total, list(f.items())] for h, (total, f) in self.counts.items()],
        }
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))

    @staticmethod
    def load(path: str | Path) -> NGramLM:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("format") != "modivision-ngram-v1":
            raise ValueError("not a ModiVision n-gram file")
        model = NGramLM(data["order"], data["vocab_size"])
        model.counts = {tuple(h): [total, dict(map(tuple, followers))] for h, total, followers in data["counts"]}
        return model
