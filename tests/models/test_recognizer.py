import numpy as np
import pytest
import torch

from modivision.inference.decoding.ctc import beam_search, forced_alignment, greedy_decode
from modivision.models.sequence.recognizer import Recognizer, RecognizerConfig, join_lines, line_positions
from modivision.models.transformers.attention import AttentionDecoder, DecoderConfig
from modivision.training.augment import AugmentConfig, augment

SMALL = dict(vocab_size=7, line_height=32, stem_channels=8, stage_channels=(8, 16, 16), stage_blocks=(1, 1, 1),
             sequence_layers=1, sequence_hidden=16, dropout=0.0)  # fmt: skip


def small_model(**changes) -> Recognizer:
    torch.manual_seed(0)
    return Recognizer(RecognizerConfig(**{**SMALL, **changes}))


@pytest.mark.parametrize("sequence_model", ["bilstm", "transformer", "none"])
@pytest.mark.parametrize("pooling", ["max", "flatten"])
def test_output_shape_and_normalisation(sequence_model, pooling):
    model = small_model(sequence_model=sequence_model, column_pooling=pooling).eval()
    out = model(torch.rand(3, 1, 32, 64), torch.tensor([64, 33, 5]))
    assert out.log_probs.shape == (3, 16, 7)
    assert out.lengths.tolist() == [16, 9, 2]
    assert torch.allclose(out.log_probs.exp().sum(-1), torch.ones(3, 16), atol=1e-5)


@pytest.mark.parametrize("sequence_model", ["bilstm", "transformer"])
def test_padding_does_not_change_valid_steps(sequence_model):
    """A line must give the same result alone and next to a wider line, away from the padded border."""
    model = small_model(sequence_model=sequence_model).eval()
    line = torch.zeros(1, 1, 32, 64)
    line[..., 8:24, 8:40] = 1
    alone = model(line, torch.tensor([64]))
    padded = model(torch.nn.functional.pad(line, (0, 64)), torch.tensor([64]))
    assert torch.allclose(alone.log_probs[0, :16], padded.log_probs[0, :16], atol=1e-4)


def test_join_lines_keeps_reading_order_and_drops_padding():
    values = torch.arange(12.0).reshape(3, 4, 1)
    joined, lengths = join_lines(values, torch.tensor([2, 4, 1]), [2, 1])
    assert lengths.tolist() == [6, 1]
    assert joined[0, :, 0].tolist() == [0, 1, 4, 5, 6, 7]
    assert joined[1, 0, 0] == 8
    step, line = line_positions(torch.tensor([2, 4, 1]), [2, 1])
    assert step[0].tolist() == [0, 1, 0, 1, 2, 3]
    assert line[0].tolist() == [0, 0, 1, 1, 1, 1]
    with pytest.raises(ValueError):
        join_lines(values, torch.tensor([2, 4, 1]), [2])


def test_config_roundtrip():
    cfg = RecognizerConfig(**SMALL, decoder=DecoderConfig(vocab_size=10, bos=7, eos=8, pad=9, dim=16, heads=2))
    assert RecognizerConfig.from_dict(cfg.to_dict()) == cfg


def test_cached_generation_matches_teacher_forcing():
    torch.manual_seed(0)
    cfg = DecoderConfig(vocab_size=10, bos=7, eos=8, pad=9, dim=16, layers=2, heads=2, dropout=0.0, max_length=12)
    decoder = AttentionDecoder(cfg, memory_dim=6).eval()
    memory, lengths = torch.rand(2, 5, 6), torch.tensor([5, 3])
    step = torch.arange(5).expand(2, 5)
    prepared = decoder.prepare_memory(memory, lengths, step, torch.zeros_like(step))
    tokens, scores = decoder.generate(prepared, 2)
    full = torch.cat([torch.full((2, 1), cfg.bos), tokens[:, :-1]], 1)
    logits = decoder(full, prepared).log_softmax(-1)
    for b in range(2):
        for t in range(tokens.shape[1]):
            assert logits[b, t].argmax() == tokens[b, t]
            assert torch.isclose(logits[b, t].max(), scores[b, t], atol=1e-4)
            if tokens[b, t] == cfg.eos:
                break


def test_decoder_ignores_padded_memory():
    torch.manual_seed(0)
    cfg = DecoderConfig(vocab_size=10, bos=7, eos=8, pad=9, dim=16, layers=1, heads=2, dropout=0.0)
    decoder = AttentionDecoder(cfg, memory_dim=6).eval()
    memory = torch.rand(1, 5, 6)
    changed = memory.clone()
    changed[:, 3:] = 99
    step = torch.arange(5)[None]
    args = (torch.tensor([3]), step, torch.zeros_like(step))
    tokens = torch.tensor([[7, 1, 2]])
    a, b = (decoder(tokens, decoder.prepare_memory(m, *args)) for m in (memory, changed))
    assert torch.allclose(a, b, atol=1e-5)


class TestDecoding:
    @staticmethod
    def brute_force(log_probs: np.ndarray) -> dict[tuple, float]:
        """Exact probability of every label sequence, by enumerating all paths."""
        totals: dict[tuple, float] = {}
        steps, classes = log_probs.shape
        for code in range(classes**steps):
            path = [(code // classes**t) % classes for t in range(steps)]
            label = tuple(s for i, s in enumerate(path) if s and (i == 0 or s != path[i - 1]))
            totals[label] = totals.get(label, 0.0) + float(np.exp(sum(log_probs[t, s] for t, s in enumerate(path))))
        return totals

    def test_beam_search_finds_the_exact_best_sequence(self):
        rng = np.random.default_rng(0)
        for _ in range(25):
            logits = rng.normal(size=(5, 4)) * 1.5
            log_probs = logits - np.log(np.exp(logits).sum(1, keepdims=True))
            exact = self.brute_force(log_probs)
            best = max(exact, key=exact.get)
            found, score = beam_search(log_probs, beam_width=500, symbol_threshold=-99, blank_skip=1.0)[0]
            assert tuple(found) == best
            assert np.isclose(np.exp(score), exact[best])

    def test_language_model_can_change_the_result(self):
        class PreferTwo:
            def initial_state(self):
                return 0

            def score(self, state, symbol):
                return (0.0 if symbol == 2 else -5.0), state

        log_probs = np.log(np.array([[0.1, 0.5, 0.4]]))
        assert beam_search(log_probs)[0][0] == [1]
        assert beam_search(log_probs, lm=PreferTwo(), lm_weight=1.0)[0][0] == [2]

    def test_greedy_collapses_repeats_and_reports_confidence(self):
        p = np.full((6, 3), 0.05)
        for t, s in enumerate([1, 1, 0, 1, 2, 2]):
            p[t, s] = 0.9
        p[5, 2] = 0.8
        out = greedy_decode(np.log(p))
        assert out.ids == [1, 1, 2]
        assert out.frames == [0, 3, 4]
        assert np.allclose(out.confidence, 0.9)

    def test_forced_alignment_matches_enumeration(self):
        rng = np.random.default_rng(1)
        for target in ([1, 2], [1, 1], [3]):
            logits = rng.normal(size=(5, 4)) * 2
            log_probs = logits - np.log(np.exp(logits).sum(1, keepdims=True))
            best, best_path = -np.inf, None
            for code in range(4**5):
                path = [(code // 4**t) % 4 for t in range(5)]
                if [s for i, s in enumerate(path) if s and (i == 0 or s != path[i - 1])] == target:
                    score = sum(log_probs[t, s] for t, s in enumerate(path))
                    if score > best:
                        best, best_path = score, path
            first, mean = forced_alignment(log_probs, target)
            expected = [i for i, s in enumerate(best_path) if s and (i == 0 or s != best_path[i - 1])]
            assert first.tolist() == expected
            assert np.isclose(mean * 5, best)

    def test_alignment_rejects_targets_that_do_not_fit(self):
        with pytest.raises(ValueError):
            forced_alignment(np.log(np.full((2, 3), 1 / 3)), [1, 1])


class TestAugment:
    def test_identity_geometry_preserves_the_image(self):
        ink = torch.zeros(1, 1, 32, 64)
        ink[..., 10:20, 12:30] = 1
        cfg = AugmentConfig(scale_x=(1, 1), scale_y=(1, 1), slant=0, slope=0, shift_y=0, elastic_prob=0, stroke_prob=0,
                            speckle_prob=0, dropout_prob=0, erase_prob=0, geometry_prob=1.0)  # fmt: skip
        out, widths = augment(ink, torch.tensor([64]), cfg)
        assert widths.tolist() == [64]
        assert torch.allclose(out, ink, atol=1e-5)

    def test_shear_and_scaling_keep_all_ink_inside_the_reported_width(self):
        torch.manual_seed(0)
        ink = torch.zeros(16, 1, 64, 320)
        ink[..., 16:48, 4:296] = 1
        cfg = AugmentConfig(geometry_prob=1, elastic_prob=0, stroke_prob=0, speckle_prob=0, dropout_prob=0,
                            erase_prob=0, shift_y=0, slope=0, scale_y=(1, 1))  # fmt: skip
        out, widths = augment(ink, torch.full((16,), 300), cfg)
        assert out.shape[-1] % 32 == 0 and out.shape[-1] >= int(widths.max())
        for i in range(16):
            assert out[i, ..., int(widths[i]) :].sum() == 0
            kept = out[i].sum() / (int(widths[i]) / (300 + 1e-9))
            assert kept > 0.75 * ink[i].sum()

    def test_output_stays_in_range(self):
        torch.manual_seed(0)
        out, _ = augment((torch.rand(8, 1, 64, 128) > 0.7).float(), torch.full((8,), 128), AugmentConfig())
        assert out.min() >= 0 and out.max() <= 1.0001 and torch.isfinite(out).all()
