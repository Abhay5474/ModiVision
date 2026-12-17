"""Train/validation/test splits that keep copies and neighbouring crops of one document apart.

MoDeTrans has no document or writer labels. What is known: neighbouring file numbers usually come from the same document,
two long manuscripts fill 83-177 and 391-589, and some passages occur again under distant numbers. The split therefore
takes validation and test data as contiguous blocks of file numbers outside the long manuscripts, leaves out a guard of a
few crops on both sides of each block, and leaves out every copy of a held-out crop together with that copy's neighbours.

This separates documents as far as the available information allows. It cannot prove that no writer occurs on both sides.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PARTS = ("train", "val", "test", "excluded")


@dataclass(frozen=True)
class Split:
    version: str
    assignments: Mapping[str, list[str]]
    groups: Mapping[str, str]

    def ids(self, part: str) -> list[str]:
        return list(self.assignments[part])

    def group_of(self, sample_id: str) -> str:
        return self.groups[sample_id]


def assignments_hash(assignments: Mapping[str, Iterable[str]]) -> str:
    text = json.dumps({p: sorted(assignments[p]) for p in PARTS}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def load_split(path: str | Path) -> Split:
    """Load a split and check that it is complete, free of overlaps and unmodified."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assignments = data["assignments"]
    everything = [i for p in PARTS for i in assignments[p]]
    if len(everything) != len(set(everything)):
        raise ValueError("a sample is assigned more than once")
    if set(everything) != set(data["groups"]):
        raise ValueError("assignments and groups do not cover the same samples")
    if assignments_hash(assignments) != data["assignments_sha256"]:
        raise ValueError("the split file was changed after it was created")
    return Split(data["split_version"], assignments, data["groups"])


def grouped_split(
    numbers: list[int],
    copies: list[tuple[int, int]],
    *,
    train_only: list[tuple[int, int]],
    not_held_out: set[int],
    block: int,
    blocks_per_part: int,
    guard: int,
    copy_guard: int,
    seed: int,
) -> dict[str, list[int]]:
    """Choose held-out blocks evenly over the file-number range and remove everything that could leak into training."""
    in_manuscript = {n for a, b in train_only for n in range(a, b + 1)}
    free = [n for n in numbers if n not in in_manuscript]
    runs = np.split(np.asarray(free), np.flatnonzero(np.diff(free) > 1) + 1)
    step = block + 2 * guard
    candidates = [list(map(int, r[i + guard : i + guard + block])) for r in runs for i in range(0, len(r) - step + 1, step)]
    if len(candidates) < 2 * blocks_per_part:
        raise ValueError(f"only {len(candidates)} blocks available")
    # One validation and one test block from each stratum of the number range, so both cover the same variety.
    rng = np.random.default_rng(seed)
    parts: dict[str, list[int]] = {p: [] for p in PARTS}
    for stratum in np.array_split(np.arange(len(candidates)), blocks_per_part):
        val, test = rng.permutation(stratum)[:2]
        parts["val"] += [n for n in candidates[val] if n not in not_held_out]
        parts["test"] += [n for n in candidates[test] if n not in not_held_out]

    partner: dict[int, set[int]] = {}
    for a, b in copies:
        partner.setdefault(a, set()).add(b)
        partner.setdefault(b, set()).add(a)
    val, test = set(parts["val"]), set(parts["test"])
    # Validation and test must not share writing either; the validation copy goes.
    val -= {n for n in val if reach(n, partner) & test}
    held_out = val | test
    excluded = set()
    for n in held_out:
        excluded.update(range(n - guard, n + guard + 1))
        for c in reach(n, partner) - {n}:
            excluded.update(range(c - copy_guard, c + copy_guard + 1))
    excluded = (excluded | set(parts["val"])) - held_out
    parts = {
        "val": sorted(val),
        "test": sorted(test),
        "excluded": sorted(excluded & set(numbers)),
        "train": [n for n in numbers if n not in held_out and n not in excluded],
    }
    return parts


def reach(start: int, partner: Mapping[int, set[int]]) -> set[int]:
    """All crops connected to one crop by a chain of copies, including itself."""
    seen, stack = {start}, [start]
    while stack:
        for other in partner.get(stack.pop(), ()):
            if other not in seen:
                seen.add(other)
                stack.append(other)
    return seen
