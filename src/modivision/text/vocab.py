"""Versioned character vocabulary for the recognisers.

The alphabet is fixed in advance instead of being collected from a training split, so every experiment shares one
output layer layout and no information about validation or test labels leaks into a model. Index 0 is always the CTC
blank. The three control symbols follow the characters and are only used by autoregressive decoders.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

VOCAB_VERSION = "vocab-v1"

_SIGNS = "ँंः"
_INDEPENDENT_VOWELS = "अआइईउऊऋऍएऐऑओऔ"
_CONSONANTS = "कखगघङचछजझञटठडढणतथदधनपफबभमयरऱलळवशषसह"
_DEPENDENT = "़ऽािीुूृॅेैॉोौ्"
_DIGITS = "०१२३४५६७८९"
# "σ" and ASCII "6" are how the MoDeTrans transcribers typed an S-shaped fraction/measure sign. Both are kept as they
# were typed; deciding whether they are the same sign needs a Modi expert.
_SYMBOLS = "।॥/σ6"

CHARACTERS_V1 = " " + _SIGNS + _INDEPENDENT_VOWELS + _CONSONANTS + _DEPENDENT + _DIGITS + _SYMBOLS


@dataclass(frozen=True)
class Vocabulary:
    characters: str = CHARACTERS_V1
    version: str = VOCAB_VERSION
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(set(self.characters)) != len(self.characters):
            raise ValueError("vocabulary contains duplicate characters")
        object.__setattr__(self, "_index", {ch: i + 1 for i, ch in enumerate(self.characters)})

    @property
    def blank(self) -> int:
        return 0

    @property
    def bos(self) -> int:
        return len(self.characters) + 1

    @property
    def eos(self) -> int:
        return len(self.characters) + 2

    @property
    def pad(self) -> int:
        return len(self.characters) + 3

    @property
    def ctc_size(self) -> int:
        """Number of CTC classes: blank plus every character."""
        return len(self.characters) + 1

    @property
    def decoder_size(self) -> int:
        """Number of classes for an autoregressive decoder: CTC classes plus bos, eos and pad."""
        return len(self.characters) + 4

    def encode(self, text: str) -> list[int]:
        """Encode normalised text. Raises ``KeyError`` on characters outside the vocabulary."""
        try:
            return [self._index[ch] for ch in text]
        except KeyError as exc:
            ch = exc.args[0]
            raise KeyError(f"character {ch!r} (U+{ord(ch):04X}) is not in {self.version}") from None

    def decode(self, ids: Iterable[int]) -> str:
        """Decode indices, skipping the blank and control symbols."""
        n = len(self.characters)
        return "".join(self.characters[i - 1] for i in ids if 1 <= i <= n)

    def unknown_characters(self, texts: Sequence[str]) -> set[str]:
        return {ch for text in texts for ch in text if ch not in self._index}
