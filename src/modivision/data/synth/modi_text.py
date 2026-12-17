"""Letter-by-letter mapping from Devanagari to the Modi Unicode block (U+11600-U+1165F).

The mapping covers every character of :data:`modivision.text.vocab.CHARACTERS_V1`. It changes the script only. Spelling,
doubled vowel signs and abbreviations stay exactly as they are, because the synthetic image must show what its label
says. Sources: the Unicode names list and A. Pandey, "Proposal to Encode the Modi Script in ISO/IEC 10646",
Unicode document L2/11-212R2 (2011), cited below as [Pandey].

Characters without a direct Modi counterpart:

=============  ==============================================================================================
``ँ``          Anusvara. Modi marks all nasalisation with the anusvara [Pandey 4.9.1].
``ऍ ॅ ऑ ॉ``    Base vowel plus ARDHACANDRA, which Modi uses for English sounds in loanwords [Pandey 4.14].
``ऱ``          RA. In ``ऱ्`` it becomes RA + VIRAMA + ZWJ, the encoding of the "eyelash ra" [Pandey 4.9].
``़ ऽ``        Nothing is drawn. Modi has no nukta and no avagraha sign. In the MoDeTrans crops that contain an
               avagraha in the transcription (numbers 402 and 476) no such sign is visible in the writing.
``σ 6``        Kept as they are. The renderer draws the S-shaped measure sign they stand for.
``/``          Kept as it is. Both fonts contain it.
=============  ==============================================================================================
"""

from __future__ import annotations

import numpy as np

VIRAMA = "\U0001163f"
ZWJ = "\u200d"
SIGN_I, SIGN_II = "\U00011631", "\U00011632"
SIGN_U, SIGN_UU = "\U00011633", "\U00011634"
LETTER_I, LETTER_II = "\U00011602", "\U00011603"
LETTER_U, LETTER_UU = "\U00011604", "\U00011605"
RA = "\U00011628"
ARDHACANDRA = "\U00011640"
ANUSVARA = "\U0001163d"
VISARGA = "\U0001163e"

#: Characters that the renderer draws from its own strokes because no Modi code point exists for them.
MEASURE_SIGNS = "σ6"

#: Characters of the vocabulary that leave no ink, so a synthetic label containing them would be wrong.
INVISIBLE = "़ऽ"


def _run(devanagari: str, first: int) -> dict[str, str]:
    return {ch: chr(first + i) for i, ch in enumerate(devanagari)}


DEVANAGARI_TO_MODI: dict[str, str] = {
    **_run("अआइईउऊऋ", 0x11600),
    **_run("एऐओऔ", 0x1160A),
    **_run("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ", 0x1160E),
    **_run("ािीुूृ", 0x11630),
    **_run("ेैोौ", 0x11639),
    "ं": ANUSVARA,
    "ः": VISARGA,
    "्": VIRAMA,
    "ँ": ANUSVARA,
    "ऍ": "\U00011600" + ARDHACANDRA,
    "ऑ": "\U00011601" + ARDHACANDRA,
    "ॅ": ARDHACANDRA,
    "ॉ": "\U00011630" + ARDHACANDRA,
    "ऱ": RA,
    "़": "",
    "ऽ": "",
    "।": "\U00011641",
    "॥": "\U00011642",
    **_run("०१२३४५६७८९", 0x11650),
    " ": " ",
    "/": "/",
    "σ": "σ",
    "6": "6",
}


def devanagari_to_modi(text: str) -> str:
    """Return the Modi spelling of normalised Devanagari text.

    Raises ``KeyError`` for characters outside the project vocabulary, so that a label can never silently promise a
    character that the image does not show.
    """
    # The eyelash ra needs a joiner; without it the fonts would draw the ordinary repha.
    text = text.replace("ऱ्", "\0")
    out = []
    for ch in text:
        if ch == "\0":
            out.append(RA + VIRAMA + ZWJ)
        else:
            try:
                out.append(DEVANAGARI_TO_MODI[ch])
            except KeyError:
                raise KeyError(f"character {ch!r} (U+{ord(ch):04X}) has no Modi mapping") from None
    return "".join(out)


_MERGE_I = str.maketrans({SIGN_I: SIGN_II, LETTER_I: LETTER_II})
_MERGE_U = str.maketrans({SIGN_UU: SIGN_U, LETTER_UU: LETTER_U})
_SWAP = str.maketrans(
    {
        SIGN_I: SIGN_II,
        SIGN_II: SIGN_I,
        SIGN_U: SIGN_UU,
        SIGN_UU: SIGN_U,
        LETTER_I: LETTER_II,
        LETTER_II: LETTER_I,
        LETTER_U: LETTER_UU,
        LETTER_UU: LETTER_U,
    }
)


def merge_vowel_length(modi: str) -> str:
    """Write short and long i with the long sign and short and long u with the short sign.

    This is the usual historical practice: "The sign -II is used for writing both i and ī; -U is used for both u and ū"
    [Pandey 4.5].
    """
    return modi.translate(_MERGE_I).translate(_MERGE_U)


def swap_vowel_length(modi: str, rng: np.random.Generator, probability: float) -> str:
    """Exchange each i/ī and u/ū sign for its partner with the given probability."""
    if probability <= 0:
        return modi
    return "".join(
        ch.translate(_SWAP) if ord(ch) in _SWAP and rng.random() < probability else ch for ch in modi
    )
