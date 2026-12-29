"""WordGPT decoder. Default dimensions and parameter names match the original run."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Config:
    vocab: int = 150_816
    context: int = 128
    width: int = 256
    heads: int = 8
    layers: int = 6
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.width % cfg.heads:
            raise ValueError("Embedding width must be divisible by the head count")
        self.heads = cfg.heads
        self.head_dim = cfg.width // cfg.heads
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width)
        self.proj = nn.Linear(cfg.width, cfg.width)
        self.dropout = nn.Dropout(cfg.dropout)
        self.register_buffer("mask", torch.tril(torch.ones(cfg.context, cfg.context)))

    def forward(self, x, collect=None):
        batch, length, width = x.shape
        q, k, v = (
            t.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
            for t in self.qkv(x).chunk(3, dim=-1)
        )
        scores = (q @ k.transpose(-2, -1)) / self.head_dim**0.5
        scores = scores.masked_fill(self.mask[:length, :length] == 0, -torch.inf)
        weights = F.softmax(scores, dim=-1)
        # Capture only on request. Never store per-user state on the module.
        if collect is not None:
            collect.append(weights.detach())
        values = self.dropout(weights) @ v
        values = values.transpose(1, 2).contiguous().view(batch, length, width)
        return self.dropout(self.proj(values))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(cfg.width, 4 * cfg.width),
            nn.GELU(),
            nn.Linear(4 * cfg.width, cfg.width),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.width)
        self.attention = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.width)
        self.feed_forward = FeedForward(cfg)

    def forward(self, x, collect=None):
        x = x + self.attention(self.ln1(x), collect)
        return x + self.feed_forward(self.ln2(x))


class WordGPT(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or Config()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab, cfg.width)
        self.position_embedding = nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.layers))
        self.ln_f = nn.LayerNorm(cfg.width)
        self.lm_head = nn.Linear(cfg.width, cfg.vocab, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None, *, last_only=False, collect=None):
        length = idx.size(1)
        if not 1 <= length <= self.cfg.context:
            raise ValueError(f"Expected 1 to {self.cfg.context} input tokens")
        if last_only and targets is not None:
            raise ValueError("Training requires logits for the full sequence")
        positions = torch.arange(length, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x, collect)
        # Avoid a [batch, context, vocabulary] projection on every decoding step.
        logits = self.lm_head(self.ln_f(x[:, -1:] if last_only else x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), ignore_index=1)
        return logits, loss
