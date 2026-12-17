"""CTC decoding: greedy search, prefix beam search with an optional character language model, and forced alignment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

BLANK = 0


@dataclass(frozen=True)
class DecodedText:
    ids: list[int]
    confidence: list[float]  # posterior of each emitted character, not calibrated
    frames: list[int]  # time step at which each character is most probable


def greedy_decode(log_probs: np.ndarray) -> DecodedText:
    """Best-path decoding of ``[T, C]`` log-probabilities."""
    best = log_probs.argmax(1)
    ids: list[int] = []
    confidence: list[float] = []
    frames: list[int] = []
    previous = BLANK
    for t, symbol in enumerate(best.tolist()):
        if symbol != BLANK:
            p = float(np.exp(log_probs[t, symbol]))
            if symbol != previous:
                ids.append(symbol)
                confidence.append(p)
                frames.append(t)
            elif p > confidence[-1]:
                confidence[-1], frames[-1] = p, t
        previous = symbol
    return DecodedText(ids, confidence, frames)


class CharacterLM(Protocol):
    """Scores the next symbol given the history. States are opaque and hashable."""

    def initial_state(self) -> object: ...

    def score(self, state: object, symbol: int) -> tuple[float, object]:
        """Natural-log probability of ``symbol`` and the following state."""
        ...


def beam_search(
    log_probs: np.ndarray,
    beam_width: int = 25,
    lm: CharacterLM | None = None,
    lm_weight: float = 0.0,
    insertion_bonus: float = 0.0,
    symbol_threshold: float = -7.0,
    blank_skip: float = 0.9995,
    n_best: int = 1,
) -> list[tuple[list[int], float]]:
    """Prefix beam search over ``[T, C]`` log-probabilities.

    The score of a prefix is ``log p_ctc + lm_weight * log p_lm + insertion_bonus * length``. Symbols below
    ``symbol_threshold`` in a frame are not expanded, and frames that are almost certainly blank only extend existing
    prefixes with a blank, which is what makes this usable in plain Python.
    """
    neg_inf = float("-inf")
    state0 = lm.initial_state() if lm else None
    # prefix -> [log p ending in blank, log p ending in a symbol]
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}
    side: dict[tuple[int, ...], tuple[float, object]] = {(): (0.0, state0)}  # language score and state per prefix
    log_skip = np.log(blank_skip)
    for frame in log_probs:
        p_blank = float(frame[BLANK])
        if p_blank > log_skip:
            beams = {p: (_logadd(b, nb) + p_blank, neg_inf) for p, (b, nb) in beams.items()}
            continue
        symbols = [int(s) for s in np.flatnonzero(frame > symbol_threshold) if s != BLANK]
        scores = {s: float(frame[s]) for s in symbols}
        new: dict[tuple[int, ...], list[float]] = {}
        for prefix, (b, nb) in beams.items():
            total = _logadd(b, nb)
            entry = new.setdefault(prefix, [neg_inf, neg_inf])
            entry[0] = _logadd(entry[0], total + p_blank)
            last = prefix[-1] if prefix else None
            for s, p in scores.items():
                if s == last:
                    entry[1] = _logadd(entry[1], nb + p)  # repeated frame of the same character
                    gain = b + p  # a genuinely doubled character needs a blank in between
                else:
                    gain = total + p
                if gain == neg_inf:
                    continue
                extended = prefix + (s,)
                if extended not in side:
                    lang, state = side[prefix]
                    if lm:
                        step, state = lm.score(state, s)
                        lang += lm_weight * step
                    side[extended] = (lang + insertion_bonus, state)
                target = new.setdefault(extended, [neg_inf, neg_inf])
                target[1] = _logadd(target[1], gain)
        ranked = sorted(new.items(), key=lambda kv: -(_logadd(*kv[1]) + side[kv[0]][0]))[:beam_width]
        beams = {p: (v[0], v[1]) for p, v in ranked}
        side = {p: side[p] for p in beams}
    final = sorted(((list(p), _logadd(*v) + side[p][0]) for p, v in beams.items()), key=lambda x: -x[1])
    return final[:n_best]


def _logadd(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    if b == float("-inf"):
        return a
    return a + float(np.log1p(np.exp(b - a)))


def forced_alignment(log_probs: np.ndarray, target: Sequence[int]) -> tuple[np.ndarray, float]:
    """Most probable CTC alignment of a known target.

    Returns the first frame of each target symbol and the mean log-probability per frame of the best path. Raises
    ``ValueError`` when the target does not fit into the available frames.
    """
    n_frames = log_probs.shape[0]
    if not len(target):
        return np.zeros(0, dtype=np.int64), float(log_probs[:, BLANK].mean())
    states = np.full(2 * len(target) + 1, BLANK, dtype=np.int64)
    states[1::2] = target
    emit = log_probs[:, states]
    n_states = len(states)
    can_skip = np.zeros(n_states, dtype=bool)  # entering state s directly from s - 2
    can_skip[2:] = (states[2:] != BLANK) & (states[2:] != states[:-2])
    score = np.full(n_states, -np.inf)
    score[:2] = emit[0, :2]
    back = np.zeros((n_frames, n_states), dtype=np.int8)
    for t in range(1, n_frames):
        step = np.concatenate([[-np.inf], score[:-1]])
        skip = np.where(can_skip, np.concatenate([[-np.inf, -np.inf], score[:-2]]), -np.inf)
        options = np.stack([score, step, skip])
        back[t] = options.argmax(0)
        score = options.max(0) + emit[t]
    s = n_states - 1 if score[-1] >= score[-2] else n_states - 2
    if not np.isfinite(score[s]):
        raise ValueError("target does not fit into the available frames")
    total = float(score[s])
    first = np.zeros(len(target), dtype=np.int64)
    for t in range(n_frames - 1, -1, -1):
        if s % 2:
            first[s // 2] = t
        s -= int(back[t, s])
    return first, total / n_frames
