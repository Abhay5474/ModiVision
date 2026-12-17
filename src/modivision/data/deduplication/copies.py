"""Finds crops that show the same physical writing under different file numbers.

Candidates come from overlapping transcriptions. A candidate counts as a copy only if the handwriting itself matches:
patches of one crop's straightened line images are searched for in the other crop's lines by normalised correlation.
Greetings that many letters share produce similar text but not matching ink, so they are rejected at this step.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from modivision.text.normalize import fold_for_modi, normalize_target

PATCH_HEIGHT = 32
PATCH_WIDTH = 96
STRETCHES = (0.6, 0.68, 0.76, 0.84, 0.92, 1.0, 1.08, 1.18, 1.3, 1.45, 1.6)  # crops were resized unevenly


def text_candidates(
    raw_texts: Mapping[str, str], n: int = 5, min_shared: int = 5, min_containment: float = 0.12, max_frequency: int = 60
) -> dict[tuple[str, str], float]:
    """Pairs whose transcriptions share n-grams, with the share of the shorter text that is covered."""
    grams = {}
    for key, raw in raw_texts.items():
        text = fold_for_modi(normalize_target(raw))
        grams[key] = {text[i : i + n] for i in range(len(text) - n + 1)}
    index: dict[str, list[str]] = defaultdict(list)
    for key, values in grams.items():
        for g in values:
            index[g].append(key)
    shared: Counter = Counter()
    for keys in index.values():
        if len(keys) <= max_frequency:
            for i, a in enumerate(keys):
                for b in keys[i + 1 :]:
                    shared[(a, b)] += 1
    out = {}
    for (a, b), count in shared.items():
        containment = count / max(1, min(len(grams[a]), len(grams[b])))
        if count >= min_shared and containment >= min_containment:
            out[(a, b)] = containment
    return out


def prepare_line(image: np.ndarray, stretch: float = 1.0) -> np.ndarray:
    """Small, slightly blurred ink map of a line image, tolerant to differences in binarisation."""
    width = max(8, round(image.shape[1] * PATCH_HEIGHT / image.shape[0] * stretch))
    small = cv2.resize(image, (width, PATCH_HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(1.0 - small.astype(np.float32) / 255.0, (0, 0), 1.0)


def patches(line: np.ndarray) -> list[np.ndarray]:
    """Non-overlapping patches that contain enough writing to be distinctive."""
    starts = range(0, max(1, line.shape[1] - PATCH_WIDTH + 1), PATCH_WIDTH)
    cut = [line[:, s : s + PATCH_WIDTH] for s in starts]
    return [p for p in cut if p.shape[1] == PATCH_WIDTH and p[PATCH_HEIGHT // 2 :].mean() > 0.05]


@dataclass(frozen=True)
class Match:
    best: float  # highest patch correlation
    second: float  # second highest, from another patch
    matched: int  # patches above the threshold
    patches: int


def compare(lines_a: Sequence[np.ndarray], lines_b: Sequence[np.ndarray], threshold: float = 0.72) -> Match:
    """Search every patch of ``a`` in all lines of ``b``, allowing for different horizontal scale and small shifts."""
    templates = [p for line in lines_a for p in patches(prepare_line(line))]
    scores = np.zeros(len(templates))
    targets = [
        cv2.copyMakeBorder(prepare_line(line, s), 3, 3, 0, 0, cv2.BORDER_CONSTANT, value=0.0)
        for line in lines_b
        for s in STRETCHES
    ]
    for i, template in enumerate(templates):
        for target in targets:
            if target.shape[1] >= PATCH_WIDTH:
                found = float(cv2.matchTemplate(target, template, cv2.TM_CCOEFF_NORMED).max())
                scores[i] = max(scores[i], found)
    ordered = np.sort(scores)[::-1]
    best, second = (float(ordered[k]) if len(ordered) > k else 0.0 for k in (0, 1))
    return Match(best, second, int((scores >= threshold).sum()), len(scores))


def compare_both(lines_a: Sequence[np.ndarray], lines_b: Sequence[np.ndarray], threshold: float = 0.72) -> Match:
    """Symmetric version: the better of searching a in b and b in a."""
    results = compare(lines_a, lines_b, threshold), compare(lines_b, lines_a, threshold)
    return max(results, key=lambda m: (m.matched, m.second))
