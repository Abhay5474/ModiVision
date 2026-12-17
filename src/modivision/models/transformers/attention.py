"""Transformer building blocks: an encoder layer and a character decoder with cached greedy generation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MAX_LINES = 16


def sinusoidal_positions(length: int, dim: int, device: torch.device, dtype: torch.dtype, offset: int = 0) -> Tensor:
    position = torch.arange(offset, offset + length, device=device, dtype=torch.float32)[:, None]
    rate = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros(length, dim, device=device)
    table[:, 0::2] = torch.sin(position * rate)
    table[:, 1::2] = torch.cos(position * rate)
    return table.to(dtype)


class Attention(nn.Module):
    """Multi-head attention with an optional key/value cache."""

    def __init__(self, dim: int, heads: int, dropout: float, context_dim: int | None = None) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads, self.dropout = heads, dropout
        self.query = nn.Linear(dim, dim)
        self.key_value = nn.Linear(context_dim or dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def project_context(self, context: Tensor) -> tuple[Tensor, Tensor]:
        k, v = self.key_value(context).chunk(2, dim=-1)
        return self._split(k), self._split(v)

    def _split(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, x: Tensor, kv: tuple[Tensor, Tensor], mask: Tensor | None = None, causal: bool = False) -> Tensor:
        """``mask`` is boolean and broadcastable to ``[B, heads, queries, keys]``; True means "may attend"."""
        y = F.scaled_dot_product_attention(
            self._split(self.query(x)), *kv, attn_mask=mask, is_causal=causal, dropout_p=self.dropout * self.training
        )
        return self.out(y.transpose(1, 2).flatten(2))


def feed_forward(dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))


class EncoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = Attention(dim, heads, dropout)
        self.ff = feed_forward(dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, keep: Tensor) -> Tensor:
        h = self.norm1(x)
        x = x + self.dropout(self.attention(h, self.attention.project_context(h), keep[:, None, None, :]))
        return x + self.dropout(self.ff(self.norm2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.self_attention = Attention(dim, heads, dropout)
        self.cross_attention = Attention(dim, heads, dropout)
        self.ff = feed_forward(dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        memory_kv: tuple[Tensor, Tensor],
        memory_mask: Tensor,
        past: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        h = self.norm1(x)
        k, v = self.self_attention.project_context(h)
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        # With a cache the single new query may see every cached step, so no causal mask is needed.
        x = x + self.dropout(self.self_attention(h, (k, v), causal=past is None and x.shape[1] > 1))
        x = x + self.dropout(self.cross_attention(self.norm2(x), memory_kv, memory_mask))
        return x + self.dropout(self.ff(self.norm3(x))), (k, v)


@dataclass(frozen=True)
class DecoderConfig:
    vocab_size: int  # includes bos, eos and pad
    bos: int
    eos: int
    pad: int
    dim: int = 256
    layers: int = 4
    heads: int = 4
    dropout: float = 0.2
    max_length: int = 512


class AttentionDecoder(nn.Module):
    """Autoregressive character decoder that reads the joined features of all lines of a crop."""

    def __init__(self, cfg: DecoderConfig, memory_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim, padding_idx=cfg.pad)
        self.memory_projection = nn.Linear(memory_dim, cfg.dim)
        self.line_embedding = nn.Embedding(MAX_LINES, cfg.dim)
        self.memory_norm = nn.LayerNorm(cfg.dim)
        self.layers = nn.ModuleList(DecoderLayer(cfg.dim, cfg.heads, cfg.dropout) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.out = nn.Linear(cfg.dim, cfg.vocab_size)
        nn.init.normal_(self.embedding.weight, std=cfg.dim**-0.5)
        nn.init.normal_(self.line_embedding.weight, std=0.02)

    def prepare_memory(self, memory: Tensor, lengths: Tensor, step_index: Tensor, line_index: Tensor):
        """Add position information to encoder features and precompute cross-attention keys and values."""
        table = sinusoidal_positions(int(step_index.max()) + 1, self.cfg.dim, memory.device, torch.float32)
        line = self.line_embedding(line_index.clamp(max=MAX_LINES - 1))
        m = self.memory_norm(self.memory_projection(memory) + table[step_index] + line)
        keep = torch.arange(memory.shape[1], device=memory.device)[None] < lengths[:, None]
        return [layer.cross_attention.project_context(m) for layer in self.layers], keep[:, None, None, :]

    def _embed(self, tokens: Tensor, offset: int = 0) -> Tensor:
        x = self.embedding(tokens) * math.sqrt(self.cfg.dim)
        return self.dropout(x + sinusoidal_positions(tokens.shape[1], self.cfg.dim, x.device, x.dtype, offset))

    def forward(self, tokens: Tensor, prepared: tuple) -> Tensor:
        """Teacher forcing. ``tokens`` start with bos; returns logits for the next token at every position."""
        memory_kv, mask = prepared
        x = self._embed(tokens)
        for layer, kv in zip(self.layers, memory_kv, strict=True):
            x, _ = layer(x, kv, mask)
        return self.out(self.norm(x))

    @torch.no_grad()
    def generate(self, prepared: tuple, batch_size: int, max_length: int | None = None) -> tuple[Tensor, Tensor]:
        """Greedy decoding. Returns tokens (without bos, padded) and the log-probability of every chosen token."""
        memory_kv, mask = prepared
        device = mask.device
        tokens = torch.full((batch_size, 1), self.cfg.bos, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        past: list = [None] * len(self.layers)
        out, scores = [], []
        for step in range(max_length or self.cfg.max_length):
            x = self._embed(tokens, offset=step)
            for i, (layer, kv) in enumerate(zip(self.layers, memory_kv, strict=True)):
                x, past[i] = layer(x, kv, mask, past[i])
            score, choice = self.out(self.norm(x))[:, -1].float().log_softmax(-1).max(-1)
            choice = choice.masked_fill(finished, self.cfg.pad)
            out.append(choice)
            scores.append(score.masked_fill(finished, 0.0))
            finished |= choice == self.cfg.eos
            if bool(finished.all()):
                break
            tokens = choice[:, None]
        return torch.stack(out, 1), torch.stack(scores, 1)
