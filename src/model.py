"""Two-block decoder with causal attention and tied token/output weights."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class Config:
    vocab: int = 8192
    context: int = 256
    dim: int = 256
    heads: int = 4
    hidden: int = 1024
    layers: int = 2
    theta: float = 10000.0
    eps: float = 1e-6
    rope: bool = True


def rotate(x, cos, sin):
    """Rotate each adjacent pair, broadcasting [T, D/2] over batch and heads."""
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class CausalAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.dim % cfg.heads == 0 and (cfg.dim // cfg.heads) % 2 == 0
        self.heads, self.width = cfg.heads, cfg.dim // cfg.heads
        self.qkv = nn.Linear(cfg.dim, 3 * cfg.dim)
        self.out = nn.Linear(cfg.dim, cfg.dim)
        self.rope = cfg.rope
        if not self.rope:
            return
        freq = cfg.theta ** (-torch.arange(0, self.width, 2).float() / self.width)
        angles = torch.outer(torch.arange(cfg.context).float(), freq)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x, return_weights=False):
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.heads, self.width)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.rope:
            q = rotate(q, self.cos[:t], self.sin[:t])
            k = rotate(k, self.cos[:t], self.sin[:t])
        if return_weights:
            # Explicit scaled scores for visualization and comparison with the fast path.
            scores = q @ k.transpose(-1, -2) / math.sqrt(self.width)
            future = torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1)
            weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
            h = weights @ v
        else:
            weights = None
            h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h.transpose(1, 2).contiguous().view(b, t, d)
        return self.out(h), weights


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.dim, eps=cfg.eps)
        self.attn = CausalAttention(cfg)
        self.norm2 = nn.RMSNorm(cfg.dim, eps=cfg.eps)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.dim, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.dim)
        )

    def forward(self, x, return_weights):
        h, weights = self.attn(self.norm1(x), return_weights)
        x = x + h
        return x + self.ffn(self.norm2(x)), weights


class TinyLM(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        for block in self.blocks:
            for layer in (block.attn.qkv, block.attn.out, block.ffn[0], block.ffn[2]):
                residual = layer is block.attn.out or layer is block.ffn[2]
                std = 0.02 / math.sqrt(2 * cfg.layers) if residual else 0.02
                nn.init.normal_(layer.weight, std=std)
                nn.init.zeros_(layer.bias)

    def forward(self, ids, return_weights=False):
        if ids.ndim != 2 or not 0 < ids.shape[1] <= self.cfg.context:
            raise ValueError("Expected [batch, length] within the configured context")
        x = self.token_embedding(ids)
        maps = []
        for block in self.blocks:
            x, weights = block(x, return_weights)
            if return_weights:
                maps.append(weights)
        logits = self.lm_head(x)
        return (logits, maps) if return_weights else logits
