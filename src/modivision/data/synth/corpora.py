"""Text for synthetic lines: random passages cut like handwritten lines, at any syllable and without regard to words."""

from __future__ import annotations

import gzip
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from modivision.text.normalize import normalize_target, split_aksharas
from modivision.text.vocab import Vocabulary

_DIGITS = "०१२३४५६७८९"


def read_sentences(path: str | Path, vocab: Vocabulary, limit: int | None = None) -> Iterator[str]:
    """Normalised lines of a plain or gzipped text file that use only characters of the vocabulary."""
    opener = gzip.open if str(path).endswith(".gz") else open
    allowed = set(vocab.characters)
    count = 0
    with opener(path, "rt", encoding="utf-8") as f:
        for raw in f:
            text = normalize_target(raw)
            if len(text) >= 8 and set(text) <= allowed:
                yield text
                count += 1
                if limit and count >= limit:
                    return


class TextSampler:
    """Draws line-length strings from several corpora with given weights."""

    def __init__(
        self,
        corpora: Sequence[Sequence[str]],
        weights: Sequence[float],
        length: tuple[int, int] = (6, 75),
        number_share: float = 0.08,
    ) -> None:
        if any(not c for c in corpora):
            raise ValueError("every corpus needs at least one text")
        self.corpora = corpora
        self.weights = np.asarray(weights, float) / np.sum(weights)
        self.length, self.number_share = length, number_share

    def sample(self, rng: np.random.Generator) -> str:
        corpus = self.corpora[int(rng.choice(len(self.corpora), p=self.weights))]
        wanted = int(rng.integers(self.length[0], self.length[1] + 1))
        text = corpus[int(rng.integers(len(corpus)))]
        while len(text) < wanted:
            text += " " + corpus[int(rng.integers(len(corpus)))]
        units = split_aksharas(text)
        sizes = np.cumsum([len(u) for u in units])
        first = int(rng.integers(0, max(1, int(np.searchsorted(sizes, sizes[-1] - wanted)) + 1)))
        offset = sizes[first - 1] if first else 0
        last = int(np.searchsorted(sizes, offset + wanted, side="right"))
        line = "".join(units[first : max(last, first + 1)]).strip()
        if rng.random() < self.number_share:
            words = line.split()
            number = "".join(rng.choice(list(_DIGITS), int(rng.integers(1, 5))))
            words.insert(int(rng.integers(0, len(words) + 1)), number)
            line = " ".join(words)
        return line or self.sample(rng)
