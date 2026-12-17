"""Shaping of Modi text with HarfBuzz and centre-line access to the glyphs of one font.

All geometry leaves this module in *letter units*: the headline is at y = 0, the baseline at y = 1 and y grows downwards,
so letters of different fonts can be mixed and scaled together.

HarfBuzz applies the joining rules of the fonts, but three situations need help. They were found by shaping every
syllable of the MoDeTrans transcriptions and looking for glyph sequences that still contain a visible virama.

1. MarathiCursive stores its word-level rules (for example the joined form of ``कर``) in the "required" OpenType
   feature, which HarfBuzz runs before it forms the repha. In ``कर्ना`` the ra is then taken away from its own cluster.
   The text is therefore cut into separate shaping runs before every RA + VIRAMA.
2. The same font expects the short i sign *before* its consonant, as in Devanagari fonts, while HarfBuzz keeps Modi
   text in logical order. ``हिक`` would come out as ``हकि``. A run therefore ends after every short i sign.
3. Noto Sans Modi has no joined form for a conjunct ending in ra when certain vowel signs follow (``प्रा``, ``त्रु``,
   ``श्रो``). It does have the conjunct itself, so the vowel sign is shaped in a run of its own.

The eyelash ra (RA + VIRAMA + ZWJ) is also shaped alone and with the repha feature off, because MarathiCursive would
otherwise draw an ordinary repha.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import freetype
import numpy as np
import uharfbuzz as hb

from modivision.data.synth.hand_signs import HAND_SIGNS, HandSign
from modivision.data.synth.modi_text import RA, SIGN_I, VIRAMA, ZWJ
from modivision.data.synth.strokes import StrokeSettings, centerlines, thin

_CONSONANT = "[\U0001160e-\U0001162f]"
_SIGN = "[\U00011630-\U0001163e\U00011640]"
_SYLLABLE = re.compile(
    f"{_CONSONANT}(?:{VIRAMA}{ZWJ}?{_CONSONANT})*(?:{VIRAMA}{ZWJ}?)?{_SIGN}*(?:{VIRAMA})?"
    f"|[\U00011600-\U0001160d]{_SIGN}*"
    "|.",
    flags=re.S,
)
_EYELASH = RA + VIRAMA + ZWJ
_REFERENCE_BAR = "\U00011622"  # PA: a full-width headline bar over an open letter
_REFERENCE_BODY = "\U0001162e"  # HA: its round bottom defines the baseline


def split_syllables(modi: str) -> list[str]:
    """Split Modi text into written syllables: a consonant cluster or vowel letter together with its signs."""
    return _SYLLABLE.findall(modi)


@dataclass(frozen=True)
class GlyphStrokes:
    """Centre-lines of one glyph in letter units."""

    points: np.ndarray  # float32 (N, 2), all strokes one after another
    lengths: np.ndarray  # int, number of points of each stroke

    @property
    def is_empty(self) -> bool:
        return len(self.points) == 0


@dataclass(frozen=True)
class PlacedGlyph:
    glyph: int | str  # glyph id of the font, or the name of a hand-drawn sign
    x: float  # pen position plus offset, in letter units
    y: float
    syllable: int  # index into the syllables of the shaped text


@dataclass(frozen=True)
class ShapedText:
    glyphs: list[PlacedGlyph]
    syllables: list[str]
    starts: np.ndarray  # x where each syllable begins, in letter units
    width: float


class ModiFont:
    """One font file with its measurements, a shaper and a cache of glyph centre-lines."""

    def __init__(self, path: str | Path, settings: StrokeSettings | None = None) -> None:
        settings = settings or StrokeSettings()
        self.path = Path(path)
        self.name = self.path.stem
        self.settings = settings
        data = self.path.read_bytes()
        self._hb_face = hb.Face(hb.Blob(data))
        self._hb_font = hb.Font(self._hb_face)
        self._ft_face = freetype.Face(str(self.path))
        self.units_per_em = self._hb_face.upem
        self._cache: dict[int | str, GlyphStrokes] = {}
        self._needs_cut: dict[str, bool] = {}
        self._virama = self._hb_font.get_nominal_glyph(ord(VIRAMA))
        if self._virama is None:
            raise ValueError(f"{self.path.name} has no Modi glyphs")
        self._measure()

    # ---- measurements -------------------------------------------------------------------------------------------

    def _bitmap(self, glyph: int, pixels_per_em: float) -> tuple[np.ndarray, float, float]:
        """Ink mask of a glyph and the pixel position of its top left corner relative to the origin (y up)."""
        self._ft_face.set_char_size(0, round(pixels_per_em * 64), 72, 72)
        self._ft_face.load_glyph(glyph, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
        slot = self._ft_face.glyph
        bitmap = slot.bitmap
        if bitmap.width == 0 or bitmap.rows == 0:
            return np.zeros((0, 0), np.uint8), 0.0, 0.0
        mask = np.array(bitmap.buffer, dtype=np.uint8).reshape(bitmap.rows, bitmap.pitch)[:, : bitmap.width] > 127
        return np.pad(mask.astype(np.uint8), 1), slot.bitmap_left - 1.0, slot.bitmap_top + 1.0

    def _measure(self) -> None:
        ppem = 400.0
        unit = self.units_per_em / ppem
        mask, _, top = self._bitmap(self._hb_font.get_nominal_glyph(ord(_REFERENCE_BAR)), ppem)
        rows = np.flatnonzero(mask.sum(axis=1) > 0.75 * (mask.shape[1] - 2))
        if len(rows) == 0:
            raise ValueError(f"{self.path.name}: no headline bar found on the letter PA")
        self.bar_y = float(top - (rows[0] + rows[-1] + 1) / 2) * unit
        self.bar_thickness = float(rows[-1] - rows[0] + 1) * unit
        mask, _, top = self._bitmap(self._hb_font.get_nominal_glyph(ord(_REFERENCE_BODY)), ppem)
        half_width = cv2.distanceTransform(mask, cv2.DIST_L2, 5)[thin(mask) > 0]
        self.stroke_width = float(2 * np.median(half_width)) * unit
        bottom = float(top - np.flatnonzero(mask.any(axis=1))[-1] - 1) * unit
        self.body = self.bar_y - (bottom + self.stroke_width / 2)

    # ---- glyph centre-lines -------------------------------------------------------------------------------------

    def strokes(self, glyph: int | str) -> GlyphStrokes:
        """Centre-lines of a glyph without its headline bar. Computed on first use."""
        cached = self._cache.get(glyph)
        if cached is None:
            cached = _from_hand(HAND_SIGNS[glyph]) if isinstance(glyph, str) else self._extract(glyph)
            self._cache[glyph] = cached
        return cached

    def _extract(self, glyph: int) -> GlyphStrokes:
        scale = self.settings.pixels_per_stroke / self.stroke_width  # pixels per font unit
        mask, left, top = self._bitmap(glyph, scale * self.units_per_em)
        if mask.size == 0:
            return GlyphStrokes(np.zeros((0, 2), np.float32), np.zeros(0, np.int64))
        polylines = centerlines(
            mask,
            stroke_px=self.settings.pixels_per_stroke,
            bar_y=top - self.bar_y * scale,
            bar_half_px=0.6 * self.bar_thickness * scale,
            settings=self.settings,
        )
        if not polylines:
            return GlyphStrokes(np.zeros((0, 2), np.float32), np.zeros(0, np.int64))
        points = np.concatenate(polylines)
        x = (points[:, 0] + left) / scale / self.body
        y = (self.bar_y - (top - points[:, 1]) / scale) / self.body
        return GlyphStrokes(
            np.stack([x, y], axis=1).astype(np.float32), np.array([len(p) for p in polylines], dtype=np.int64)
        )

    # ---- shaping ------------------------------------------------------------------------------------------------

    def _shape_run(self, text: str) -> list[tuple[int, int, float, float, float]]:
        """Glyph id, character index, x advance, x offset and y offset (font units) for one run."""
        buffer = hb.Buffer()
        buffer.add_str(text)
        buffer.flags = hb.BufferFlags.DO_NOT_INSERT_DOTTED_CIRCLE
        buffer.direction, buffer.script, buffer.language = "ltr", "Modi", "mr"
        hb.shape(self._hb_font, buffer, {"rphf": False} if text == _EYELASH else None)
        return [
            (i.codepoint, i.cluster, p.x_advance, p.x_offset, p.y_offset)
            for i, p in zip(buffer.glyph_infos, buffer.glyph_positions, strict=True)
        ]

    def shows_virama(self, text: str) -> bool:
        """Whether the font draws a separate virama when ``text`` is shaped in a single run."""
        return any(glyph == self._virama for glyph, *_ in self._shape_run(text))

    def _needs_sign_cut(self, syllable: str) -> bool:
        """Whether a conjunct only joins when its vowel signs are shaped separately (situation 3)."""
        known = self._needs_cut.get(syllable)
        if known is None:
            cluster, signs = _split_signs(syllable)
            known = bool(signs) and self.shows_virama(syllable) and not self.shows_virama(cluster)
            self._needs_cut[syllable] = known
        return known

    def _runs(self, syllables: Sequence[str], contextual: bool) -> list[str]:
        runs = [""]
        for syllable in syllables:
            hand_drawn = syllable in HAND_SIGNS or runs[-1] in HAND_SIGNS
            if not contextual or hand_drawn or syllable.startswith(RA + VIRAMA) or runs[-1].endswith(SIGN_I):
                runs.append("")
            if syllable.startswith(_EYELASH):
                runs += [_EYELASH, syllable[len(_EYELASH) :]]
            elif VIRAMA in syllable and self._needs_sign_cut(syllable):
                cluster, signs = _split_signs(syllable)
                runs[-1] += cluster
                runs.append(signs)
            else:
                runs[-1] += syllable
        return [run for run in runs if run]

    def shape(self, modi: str, contextual: bool = True) -> ShapedText:
        """Shape Modi text. With ``contextual=False`` every syllable is shaped alone, so letters never interact."""
        syllables = split_syllables(modi)
        owner = np.repeat(np.arange(len(syllables)), [len(s) for s in syllables])
        starts = np.full(len(syllables), np.nan)
        glyphs: list[PlacedGlyph] = []
        pen = 0.0
        position = 0
        for run in self._runs(syllables, contextual):
            if run in HAND_SIGNS:
                syllable = int(owner[position])
                starts[syllable] = pen
                glyphs.append(PlacedGlyph(run, pen / self.body, 0.0, syllable))
                pen += HAND_SIGNS[run].advance * self.body
                position += 1
                continue
            for glyph, cluster, advance, dx, dy in self._shape_run(run):
                syllable = int(owner[position + cluster])
                if np.isnan(starts[syllable]):
                    starts[syllable] = pen
                glyphs.append(PlacedGlyph(glyph, (pen + dx) / self.body, -dy / self.body, syllable))
                pen += advance
            position += len(run)
        # A ligature can swallow whole syllables; those start where the next visible one does.
        end = pen
        for k in range(len(starts) - 1, -1, -1):
            if np.isnan(starts[k]):
                starts[k] = end
            end = starts[k]
        return ShapedText(glyphs, syllables, starts / self.body, pen / self.body)


def _split_signs(syllable: str) -> tuple[str, str]:
    """Separate a consonant cluster from the vowel signs that follow it."""
    match = re.search(_SIGN, syllable)
    return (syllable, "") if match is None else (syllable[: match.start()], syllable[match.start() :])


def _from_hand(sign: HandSign) -> GlyphStrokes:
    polylines = [np.asarray(p, dtype=np.float32) for p in sign.polylines()]
    return GlyphStrokes(np.concatenate(polylines), np.array([len(p) for p in polylines], dtype=np.int64))
