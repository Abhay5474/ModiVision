"""Line recogniser: residual CNN encoder, recurrent or transformer sequence model, CTC head, optional attention decoder.

The network always reads single text lines. During training the outputs of all lines of one crop are joined in reading
order (:func:`join_lines`), so one loss can be computed against a transcription that has no line breaks.

The CNN follows the general recipe of Retsinas et al. (2022), "Best Practices for a Handwritten Text Recognition
System": residual blocks, max pooling over the column, and an auxiliary CTC head on the visual features.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from modivision.models.transformers.attention import AttentionDecoder, DecoderConfig, EncoderLayer, sinusoidal_positions

HORIZONTAL_STRIDE = 4


@dataclass(frozen=True)
class RecognizerConfig:
    vocab_size: int  # CTC classes including the blank
    line_height: int = 64
    stem_channels: int = 32
    stage_channels: tuple[int, int, int] = (64, 128, 256)
    stage_blocks: tuple[int, int, int] = (2, 4, 4)
    column_pooling: str = "max"  # "max" or "flatten"
    sequence_model: str = "bilstm"  # "bilstm", "transformer" or "none"
    sequence_layers: int = 3
    sequence_hidden: int = 256
    sequence_heads: int = 4
    dropout: float = 0.2
    decoder: DecoderConfig | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(data: dict) -> RecognizerConfig:
        data = dict(data)
        for key in ("stage_channels", "stage_blocks"):
            if key in data:
                data[key] = tuple(data[key])
        if data.get("decoder") is not None:
            data["decoder"] = DecoderConfig(**data["decoder"])
        return RecognizerConfig(**data)


class ResidualBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.skip = (
            nn.Identity()
            if c_in == c_out
            else nn.Sequential(nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out))
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.relu(self.body(x) + self.skip(x))


class VisualEncoder(nn.Module):
    """Maps ``[N, 1, H, W]`` ink images to ``[N, W/4, D]`` column features. The vertical stride is 8."""

    def __init__(self, cfg: RecognizerConfig) -> None:
        super().__init__()
        if cfg.line_height % 8:
            raise ValueError("line_height must be a multiple of 8")
        c0, (c1, c2, c3), (n1, n2, n3) = cfg.stem_channels, cfg.stage_channels, cfg.stage_blocks

        def stage(c_in: int, c_out: int, n: int) -> list[nn.Module]:
            return [ResidualBlock(c_in if i == 0 else c_out, c_out) for i in range(n)]

        self.layers = nn.Sequential(
            nn.Conv2d(1, c0, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU(inplace=True),
            *stage(c0, c1, n1),
            nn.MaxPool2d(2, 2),
            *stage(c1, c2, n2),
            nn.MaxPool2d((2, 1), (2, 1)),
            *stage(c2, c3, n3),
        )
        self.pooling = cfg.column_pooling
        self.output_dim = c3
        if cfg.column_pooling == "flatten":
            self.project = nn.Linear(c3 * (cfg.line_height // 8), c3)
        elif cfg.column_pooling != "max":
            raise ValueError(f"unknown column_pooling {cfg.column_pooling!r}")
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = self.layers(x)
        if self.pooling == "max":
            x = x.amax(dim=2).transpose(1, 2)
        else:
            x = self.project(x.flatten(1, 2).transpose(1, 2))
        return self.dropout(x)


class SequenceModel(nn.Module):
    def __init__(self, input_dim: int, cfg: RecognizerConfig) -> None:
        super().__init__()
        self.kind = cfg.sequence_model
        hidden = cfg.sequence_hidden
        if self.kind == "bilstm":
            self.rnn = nn.LSTM(
                input_dim,
                hidden,
                cfg.sequence_layers,
                batch_first=True,
                bidirectional=True,
                dropout=cfg.dropout if cfg.sequence_layers > 1 else 0.0,
            )
            self.output_dim = 2 * hidden
        elif self.kind == "transformer":
            self.project = nn.Linear(input_dim, hidden)
            self.layers = nn.ModuleList(
                EncoderLayer(hidden, cfg.sequence_heads, cfg.dropout) for _ in range(cfg.sequence_layers)
            )
            self.norm = nn.LayerNorm(hidden)
            self.output_dim = hidden
        elif self.kind == "none":
            self.output_dim = input_dim
        else:
            raise ValueError(f"unknown sequence_model {self.kind!r}")

    def forward(self, x: Tensor, lengths: Tensor) -> Tensor:
        if self.kind == "bilstm":
            packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
            return pad_packed_sequence(self.rnn(packed)[0], batch_first=True, total_length=x.shape[1])[0]
        if self.kind == "transformer":
            x = self.project(x)
            x = x + sinusoidal_positions(x.shape[1], x.shape[2], x.device, x.dtype)
            keep = torch.arange(x.shape[1], device=x.device)[None] < lengths.to(x.device)[:, None]
            for layer in self.layers:
                x = layer(x, keep)
            return self.norm(x)
        return x


@dataclass
class LineOutput:
    log_probs: Tensor  # [N, T, C], float32
    lengths: Tensor  # [N], valid time steps per line
    aux_log_probs: Tensor | None = None  # auxiliary head on the visual features, training only
    features: Tensor | None = field(default=None, repr=False)  # [N, T, D] input of an attention decoder


class Recognizer(nn.Module):
    def __init__(self, cfg: RecognizerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = VisualEncoder(cfg)
        self.sequence = SequenceModel(self.encoder.output_dim, cfg)
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(self.sequence.output_dim, cfg.vocab_size))
        self.aux_head = nn.Conv1d(self.encoder.output_dim, cfg.vocab_size, 3, padding=1)
        self.decoder = AttentionDecoder(cfg.decoder, self.sequence.output_dim) if cfg.decoder else None

    def forward(self, images: Tensor, widths: Tensor) -> LineOutput:
        """``images`` is ``[N, 1, H, W]`` with ink 1 and background 0; ``widths`` are the unpadded pixel widths."""
        if images.shape[2] != self.cfg.line_height or images.shape[3] % HORIZONTAL_STRIDE:
            raise ValueError(f"expected height {self.cfg.line_height} and a width divisible by {HORIZONTAL_STRIDE}")
        visual = self.encoder(images)
        lengths = torch.div(widths + HORIZONTAL_STRIDE - 1, HORIZONTAL_STRIDE, rounding_mode="floor")
        lengths = lengths.clamp(min=1, max=visual.shape[1])
        features = self.sequence(visual, lengths)
        aux = self.aux_head(visual.transpose(1, 2)).transpose(1, 2) if self.training else None
        return LineOutput(
            log_probs=self.head(features).float().log_softmax(-1),
            lengths=lengths,
            aux_log_probs=None if aux is None else aux.float().log_softmax(-1),
            features=features,
        )


def join_lines(values: Tensor, lengths: Tensor, lines_per_crop: Sequence[int]) -> tuple[Tensor, Tensor]:
    """Concatenate the valid steps of consecutive lines into crops.

    ``values`` is ``[N, T, ...]`` with the lines of each crop stored consecutively in reading order. Returns the padded
    crop tensor ``[B, T_crop, ...]`` and the crop lengths.
    """
    if sum(lines_per_crop) != values.shape[0]:
        raise ValueError("lines_per_crop does not add up to the number of lines")
    steps = [int(n) for n in lengths.tolist()]
    crops, start = [], 0
    for count in lines_per_crop:
        crops.append(torch.cat([values[i, : steps[i]] for i in range(start, start + count)]))
        start += count
    crop_lengths = torch.tensor([c.shape[0] for c in crops], dtype=torch.long, device=lengths.device)
    return pad_sequence(crops, batch_first=True), crop_lengths


def line_positions(lengths: Tensor, lines_per_crop: Sequence[int]) -> tuple[Tensor, Tensor]:
    """For every joined time step, its step index within the line and its line index within the crop."""
    steps = [int(n) for n in lengths.tolist()]
    within, line = [], []
    start = 0
    for count in lines_per_crop:
        own = steps[start : start + count]
        within.append(torch.cat([torch.arange(n) for n in own]))
        line.append(torch.cat([torch.full((n,), k, dtype=torch.long) for k, n in enumerate(own)]))
        start += count
    device = lengths.device
    return pad_sequence(within, batch_first=True).to(device), pad_sequence(line, batch_first=True).to(device)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
