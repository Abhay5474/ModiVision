"""Render one line of Modi text as a handwriting-like binarised image.

The result is a font rendering with distortion, not handwriting. The steps are:

1. Choose a writer style for the whole line, so that one line is consistent in itself.
2. Map the text to Modi, shape it, and fetch the centre-lines of all glyphs.
3. Space, slant, jitter and warp the letters; lengthen strokes above and below the line.
4. Add the headline as one long stroke, and sometimes remains of neighbouring lines.
5. Draw everything with a virtual pen, then imitate scanning: blur, noise, black-and-white conversion, dirt, scaling.

Geometry is handled in letter units (headline at y = 0, baseline at y = 1, y downwards) until the pen touches the canvas.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modivision.data.synth.config import SynthConfig, draw
from modivision.data.synth.degrade import NoiseBank, degrade
from modivision.data.synth.fonts import ModiFont, ShapedText
from modivision.data.synth.modi_text import devanagari_to_modi, merge_vowel_length, swap_vowel_length
from modivision.data.synth.pen import Pen, draw_strokes
from modivision.text.normalize import strip_spaces

_STEP = 0.06  # approximate distance between neighbouring centre-line points, letter units


@dataclass(frozen=True)
class SynthLine:
    image: np.ndarray  # uint8 (line_height, width), dark ink on white
    text: str  # the Devanagari text that was drawn
    font_name: str


@dataclass
class _Strokes:
    """Polylines stored one after another."""

    points: np.ndarray  # (N, 2)
    lengths: np.ndarray  # (S,)
    width: np.ndarray  # (S,) relative pen width of each stroke

    @staticmethod
    def join(parts: Sequence[_Strokes]) -> _Strokes:
        return _Strokes(
            np.concatenate([p.points for p in parts]),
            np.concatenate([p.lengths for p in parts]),
            np.concatenate([p.width for p in parts]),
        )

    @staticmethod
    def of(polylines: Sequence[np.ndarray], width: float = 1.0) -> _Strokes:
        return _Strokes(
            np.concatenate(polylines), np.array([len(p) for p in polylines]), np.full(len(polylines), width)
        )


class LineSynthesizer:
    """Draws text lines. One instance caches glyph centre-lines and noise textures, so reuse it."""

    def __init__(self, fonts: Sequence[Path], config: SynthConfig | None = None) -> None:
        if not fonts:
            raise ValueError("at least one font file is needed")
        self.config = config or SynthConfig()
        self.fonts = [ModiFont(path) for path in fonts]
        weights = np.array([self.config.layout.font_weights.get(f.name, 1.0) for f in self.fonts], dtype=float)
        if weights.sum() <= 0:
            raise ValueError("all fonts have weight 0")
        self._font_cdf = np.cumsum(weights / weights.sum())
        self._noise = NoiseBank()

    def render(self, text: str, rng: np.random.Generator) -> np.ndarray:
        """Image of ``text``: uint8, dark ink on white, fixed height, variable width."""
        return self.render_line(text, rng).image

    def render_line(self, text: str, rng: np.random.Generator) -> SynthLine:
        """Like :meth:`render`, with the name of the font that was chosen."""
        if not strip_spaces(text):
            raise ValueError("cannot render an empty line")
        cfg = self.config
        font = self.fonts[min(int(np.searchsorted(self._font_cdf, rng.random(), side="right")), len(self.fonts) - 1)]
        shaped, gaps = self._shape(text, font, rng)
        letters, first_x, last_x = self._letters(shaped, gaps, font, rng)
        parts = [letters]

        page, pen_cfg = cfg.page, cfg.pen
        letter_px = draw(page.letter_px, rng)
        headline_px = draw(page.headline_px, rng)
        top, bottom = -headline_px / letter_px, (page.line_height - headline_px) / letter_px

        grown = self._flourishes(letters, rng)
        if grown is not None:
            parts.append(grown)
        pen = Pen(
            width=draw(pen_cfg.stroke_width, rng),
            aspect=draw(pen_cfg.nib_aspect, rng),
            angle_deg=draw(pen_cfg.nib_angle_deg, rng),
            pressure=draw(pen_cfg.pressure, rng),
            taper=draw(pen_cfg.taper, rng),
        )
        slant = draw(cfg.layout.slant, rng)
        for part in parts:
            part.points[:, 0] -= slant * part.points[:, 1]
        headline = self._headline(first_x, last_x, pen, rng)
        wave_at = self._wave(headline, rng)
        for part in parts:
            part.points[:, 1] += wave_at(part.points[:, 0])
        parts += headline
        if rng.random() < cfg.ink.neighbour_prob:
            parts.append(self._neighbours(letters, top, bottom, rng))

        strokes = _Strokes.join([p for p in parts if len(p.lengths)])
        slope = draw(page.slope, rng)
        centre = (first_x + last_x) / 2
        strokes.points[:, 1] -= slope * (strokes.points[:, 0] - centre)

        visible = (strokes.points[:, 1] > top) & (strokes.points[:, 1] < bottom)
        x = strokes.points[visible, 0]
        left = float(x.min()) - pen.width / 2 - draw(page.margin_px, rng) / letter_px
        right = float(x.max()) + pen.width / 2 + draw(page.margin_px, rng) / letter_px
        scan_px = min(draw(cfg.ink.scan_letter_px, rng), 2.4 * letter_px)
        coverage = draw_strokes(strokes.points, strokes.lengths, strokes.width, pen, (left, top, right, bottom), scan_px, rng)
        width = max(8, int(round((right - left) * letter_px)))
        image = degrade(coverage, (width, page.line_height), scan_px, cfg.ink, self._noise, rng)
        return SynthLine(image, text, font.name)

    # ---- text and layout ----------------------------------------------------------------------------------------

    def _shape(self, text: str, font: ModiFont, rng: np.random.Generator) -> tuple[ShapedText, np.ndarray]:
        """Shape the text without spaces. Also returns, per syllable, the number of word spaces before it."""
        layout = self.config.layout
        merge = rng.random() < layout.merge_vowel_length_prob
        words = []
        for word in text.split():
            modi = devanagari_to_modi(word)
            if merge:
                modi = merge_vowel_length(modi)
            words.append(swap_vowel_length(modi, rng, layout.swap_vowel_length_prob))
        shaped = font.shape("".join(words), contextual=rng.random() < layout.contextual_prob)
        word_starts = set(np.cumsum([len(w) for w in words])[:-1].tolist())
        spaces = np.zeros(len(shaped.syllables))
        position = 0
        for k, syllable in enumerate(shaped.syllables):
            spaces[k] = position in word_starts
            position += len(syllable)
        return shaped, spaces

    def _letters(
        self, shaped: ShapedText, spaces: np.ndarray, font: ModiFont, rng: np.random.Generator
    ) -> tuple[_Strokes, float, float]:
        """Place, jitter and warp all letters. Returns the strokes and the x range of the text."""
        layout, shape = self.config.layout, self.config.shape
        n = len(shaped.syllables)
        stretch = draw(layout.letter_width, rng)

        extra = np.full(n, draw(layout.tracking, rng)) + rng.normal(0.0, draw(layout.tracking_jitter, rng), n)
        extra[0] = 0.0
        if rng.random() < layout.word_gap_prob:
            extra += spaces * draw(layout.word_gap, rng) * rng.uniform(0.5, 1.5, n)
        if spaces.any() and rng.random() < layout.blank_field_prob:
            extra[rng.choice(np.flatnonzero(spaces))] += draw(layout.blank_field, rng)
        shift = np.cumsum(extra)

        pieces = [font.strokes(g.glyph) for g in shaped.glyphs]
        keep = [k for k, piece in enumerate(pieces) if not piece.is_empty]
        if not keep:
            raise ValueError("the text leaves no ink")
        pieces = [pieces[k] for k in keep]
        glyphs = [shaped.glyphs[k] for k in keep]
        sizes = np.array([len(p.points) for p in pieces])
        local = np.concatenate([p.points for p in pieces]).astype(np.float64)
        lengths = np.concatenate([p.lengths for p in pieces])
        glyph_of = np.repeat(np.arange(len(glyphs)), sizes)
        syllable = np.array([g.syllable for g in glyphs])
        origin = np.array([[g.x, g.y] for g in glyphs])

        # The same letter gets the same deformation everywhere in the line, plus a little of its own each time.
        _, kind = np.unique([str(g.glyph) for g in glyphs], return_inverse=True)
        wavelength = draw(shape.warp_wavelength, rng)
        local = (
            local
            + _warp(local, kind[glyph_of], draw(shape.writer_warp, rng), wavelength, rng)
            + _warp(local, glyph_of, draw(shape.letter_warp, rng), wavelength, rng)
        )

        # Vowel signs and dots are separate glyphs that sit on the first glyph of their syllable.
        is_mark = np.concatenate([[False], syllable[1:] == syllable[:-1]]) & (np.diff(origin[:, 0], prepend=0) < 0.35)
        marks = rng.normal(0.0, draw(shape.mark_shift, rng), (len(glyphs), 2)) * is_mark[:, None] * (1.0, 0.6)
        points = local + (origin + marks)[glyph_of]

        owner = syllable[glyph_of]
        pivot = shaped.starts[owner]
        turn = np.radians(rng.normal(0.0, draw(shape.rotation_deg, rng), n))[owner]
        spread = draw(shape.scale, rng)
        scale_x = stretch * np.exp(rng.normal(0.0, spread, n))[owner]
        scale_y = np.exp(rng.normal(0.0, spread, n))[owner]
        down = rng.normal(0.0, draw(shape.shift_y, rng), n)[owner]
        dx, dy = (points[:, 0] - pivot) * scale_x, points[:, 1] * scale_y
        x = pivot * stretch + shift[owner] + dx * np.cos(turn) - dy * np.sin(turn)
        y = dx * np.sin(turn) + dy * np.cos(turn) + down
        strokes = _Strokes(np.stack([x, y], axis=1), lengths, np.ones(len(lengths)))
        in_band = (y > 0.1) & (y < 0.9)
        band_x = x[in_band] if in_band.any() else x
        return strokes, float(band_x.min()), float(band_x.max())

    # ---- extra strokes ------------------------------------------------------------------------------------------

    def _flourishes(self, letters: _Strokes, rng: np.random.Generator) -> _Strokes | None:
        """Lengthen the free ends of strokes that already rise above the headline or hang below the baseline."""
        shape = self.config.shape
        rise, sweep = draw(shape.ascender_growth, rng), draw(shape.descender_growth, rng)
        if rise < 0.03 and sweep < 0.03:
            return None
        points = letters.points
        last = np.cumsum(letters.lengths) - 1
        first = last - letters.lengths + 1
        inner = np.minimum(3, letters.lengths - 1)
        ends = np.concatenate([points[first], points[last]])
        outward = ends - np.concatenate([points[first + inner], points[last - inner]])
        outward /= np.maximum(np.hypot(*outward.T), 1e-9)[:, None]
        long_enough = np.tile(letters.lengths >= 5, 2)
        grown = []
        for p, d in zip(ends[long_enough], outward[long_enough], strict=True):
            if rise >= 0.03 and p[1] < -0.22 and d[1] < -0.15:
                length = rise * rng.uniform(0.3, 1.3)
                if length > 0.05:
                    side = np.array([-d[1], d[0]]) * rng.normal(0.0, 0.12) * length
                    grown.append(_bezier(p, p + d * length * 0.5 + side, p + d * length))
            elif sweep >= 0.03 and p[1] > 1.12 and d[0] < 0.2:
                length = sweep * rng.uniform(0.3, 1.3)
                if length > 0.05:
                    dip, lift = rng.uniform(0.0, 0.3), rng.uniform(0.1, 0.45) * length
                    turn_point = p + np.array([-0.45 * length, dip + 0.15])
                    grown.append(_bezier(p, p + d * 0.25 * length, turn_point, p + np.array([-length, -lift])))
        return _Strokes.of(grown, 0.9) if grown else None

    def _headline(self, first_x: float, last_x: float, pen: Pen, rng: np.random.Generator) -> list[_Strokes]:
        cfg = self.config.headline
        if rng.random() >= cfg.prob:
            return []
        start = first_x - draw(cfg.overhang_left, rng)
        stop = last_x + draw(cfg.overhang_right, rng)
        spans = [(start, stop)]
        if rng.random() < cfg.gap_prob and stop - start > 3:
            for _ in range(int(rng.integers(1, 4))):
                at, width = rng.uniform(start, stop), rng.uniform(0.1, 1.2)
                pieces = [piece for a, b in spans for piece in ((a, min(b, at)), (max(a, at + width), b))]
                spans = [piece for piece in pieces if piece[1] - piece[0] > 0.3]
        weight = draw(cfg.weight, rng)
        lines = [np.stack([x := np.arange(a, b, 2 * _STEP), np.zeros_like(x)], axis=1) for a, b in spans]
        lines = [line for line in lines if len(line) > 1]
        if rng.random() < cfg.double_prob:
            a, b = sorted(rng.uniform(start, stop, 2))
            if b - a > 1:
                x = np.arange(a, b, 2 * _STEP)
                offset = rng.uniform(0.06, 0.2) * rng.choice([-1, 1])
                lines.append(np.stack([x, offset + rng.uniform(-0.02, 0.02) * (x - a)], axis=1))
        return [_Strokes.of(lines, weight)] if lines else []

    def _wave(self, headline: list[_Strokes], rng: np.random.Generator):
        """A slow random wave. It is applied to the headline here and returned so that the letters can follow it."""
        amplitude = draw(self.config.headline.wave, rng)
        count = 4
        number = 2 * np.pi / np.exp(rng.uniform(np.log(5.0), np.log(40.0), count))
        phase = rng.uniform(0.0, 2 * np.pi, count)
        weight = rng.normal(0.0, 1.0, count) * amplitude * 0.8

        def slow(x: np.ndarray) -> np.ndarray:
            return np.sin(x[:, None] * number + phase) @ weight

        fast_number = 2 * np.pi / rng.uniform(0.8, 3.0, 3)
        fast_phase = rng.uniform(0.0, 2 * np.pi, 3)
        for part in headline:
            x = part.points[:, 0]
            part.points[:, 1] += slow(x) + np.sin(x[:, None] * fast_number + fast_phase).sum(axis=1) * amplitude * 0.12
        return slow

    def _neighbours(self, letters: _Strokes, top: float, bottom: float, rng: np.random.Generator) -> _Strokes:
        """A few strokes that enter the image from the line above or below."""
        from_below = rng.random() < 0.6
        ends = np.cumsum(letters.lengths)
        starts = ends - letters.lengths
        y = letters.points[:, 1]
        reaching = [
            k for k, (a, b) in enumerate(zip(starts, ends, strict=True))
            if (y[a:b].min() < -0.2 if from_below else y[a:b].max() > 0.9)
        ]
        if not reaching:
            return _Strokes(np.zeros((0, 2)), np.zeros(0, dtype=int), np.zeros(0))
        pieces = []
        x_low, x_high = letters.points[:, 0].min(), letters.points[:, 0].max()
        for k in rng.choice(reaching, size=int(rng.integers(1, 6))):
            piece = letters.points[starts[k] : ends[k]].copy()
            piece[:, 0] += rng.uniform(x_low, x_high) - piece[:, 0].mean()
            depth = rng.uniform(0.05, 0.45)
            piece[:, 1] += (bottom - depth - piece[:, 1].min()) if from_below else (top + depth - piece[:, 1].max())
            pieces.append(piece)
        return _Strokes.of(pieces)


def _warp(
    points: np.ndarray, group: np.ndarray, amplitude: float, wavelength: float, rng: np.random.Generator
) -> np.ndarray:
    """Smooth random displacement. Points with the same group number share one displacement field."""
    waves = 3
    angle = rng.uniform(0.0, 2 * np.pi, waves)
    number = 2 * np.pi / (wavelength * rng.uniform(0.7, 1.6, waves))
    direction = np.stack([np.cos(angle), np.sin(angle)]) * number
    phase = rng.uniform(0.0, 2 * np.pi, (int(group.max()) + 1, 2, waves))[group]
    return amplitude * 0.8 * np.sin((points @ direction)[:, None, :] + phase).sum(axis=2)


def _bezier(*control: np.ndarray) -> np.ndarray:
    """Quadratic or cubic Bezier curve sampled at the usual point distance."""
    length = sum(float(np.hypot(*(b - a))) for a, b in zip(control, control[1:], strict=False))
    t = np.linspace(0.0, 1.0, max(3, int(length / _STEP)))[:, None]
    layers = [c[None, :] for c in control]
    while len(layers) > 1:
        layers = [(1 - t) * a + t * b for a, b in zip(layers, layers[1:], strict=False)]
    return layers[0]
