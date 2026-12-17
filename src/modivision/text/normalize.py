"""Devanagari text normalisation rules.

Three forms of a transcription are always kept apart:

``raw``
    Exactly what the dataset provides. Never modified, never overwritten.
``target``
    What a recogniser is trained to emit and what metrics compare. See :func:`normalize_target`.
``folded``
    A secondary comparison form that ignores distinctions the Modi writing itself does not show
    (word spacing, vowel length). See :func:`fold_for_modi`. Never used as the headline metric.

The rules are deliberately conservative. In particular, doubled vowel signs such as ``पाा``, ``ताा`` and
``राा`` are genuine historical abbreviations and must survive normalisation unchanged.
"""

from __future__ import annotations

import re
import unicodedata

NORMALIZATION_VERSION = "norm-v1"

# Modern editorial punctuation added by transcribers. Content between brackets is kept, because in at least one
# reviewed sample the bracketed text is present in the writing; such samples carry an "editorial_brackets" flag.
_EDITORIAL_PUNCTUATION = re.compile(r"[.,?!()\[\]{}\"'‘’“”\-–—]")
_FORMAT_CHARACTERS = re.compile(r"[\u200b-\u200f\u2028-\u202e\u2060\ufeff\u00ad]")
_COLON_AS_VISARGA = re.compile(r"(?<=[\u0904-\u0939\u093e-\u094c\u0958-\u0961]):")
_WHITESPACE = re.compile(r"\s+")

_VOWEL_LENGTH_FOLD = str.maketrans({"ि": "ी", "ु": "ू", "इ": "ई", "उ": "ऊ"})


def normalize_target(raw: str) -> str:
    """Return the training/evaluation form of a transcription.

    Steps, in order: Unicode NFC; drop zero-width and other format characters; a colon typed directly after a
    Devanagari letter becomes a visarga; drop modern editorial punctuation; collapse all whitespace (including the
    newlines, which do not correspond to lines in the image) to single spaces.
    """
    text = unicodedata.normalize("NFC", raw)
    text = _FORMAT_CHARACTERS.sub("", text)
    text = _COLON_AS_VISARGA.sub("ः", text)
    text = text.replace(":", " ")
    text = _EDITORIAL_PUNCTUATION.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


def strip_spaces(text: str) -> str:
    """Remove every whitespace character. Modi is written without spaces between words."""
    return _WHITESPACE.sub("", text)


def fold_for_modi(text: str) -> str:
    """Fold distinctions that Modi writing generally does not express: word spacing and i/u vowel length."""
    return strip_spaces(text).translate(_VOWEL_LENGTH_FOLD)


def has_editorial_brackets(raw: str) -> bool:
    return bool(re.search(r"[(\[].*?[)\]]", raw, flags=re.S))


_VIRAMA = "\u094d"


def split_aksharas(text: str) -> list[str]:
    """Split text into orthographic syllables (consonant clusters plus their signs), with spaces as own units.

    ``क्षत्रिय`` becomes ``["क्ष", "त्रि", "य"]``. Marks with no base letter form their own unit.
    """
    units: list[str] = []
    for ch in text:
        is_mark = unicodedata.category(ch) in ("Mn", "Mc")
        joins_previous = bool(units) and units[-1] != " " and (
            is_mark or (units[-1].endswith(_VIRAMA) and unicodedata.category(ch) == "Lo")
        )
        if joins_previous:
            units[-1] += ch
        else:
            units.append(ch)
    return units
