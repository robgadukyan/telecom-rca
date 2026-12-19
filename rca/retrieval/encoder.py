"""Channel-aware multimodal incident encoder.

Each KPI channel becomes a token built from (i) a shared temporal CNN over its views (scale / context /
shape planes) and (ii) an MLP over its interpretable descriptors. Channel tokens then interact through
self-attention (cross-KPI patterns) and are attention-pooled into one L2-normalised embedding.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from rca.config import N_CH


@dataclass
class EncoderConfig:
    planes: tuple[str, ...] = ("scale", "context", "shape")
    n_desc: int = 15
    n_global: int = 3 + N_CH + 6   # segment descriptors + absolute levels + protocol fractions
    use_desc: bool = True
    use_conv: bool = True          # temporal CNN branch (ablation: descriptor-only tokens)
    interact: bool = True          # channel-aware token interaction (ablation: independent tokens, mean-pooled)
    width: int = 48
    emb: int = 64
    text_dim: int = 64
    n_classes: int = 11
    dropout: float = 0.15
    head: bool = False             # linear classification head (direct-classification baseline)
    extra: dict = field(default_factory=dict)


class AttnPool(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q = nn.Parameter(torch.randn(d) * 0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        a = torch.softmax(tokens @ self.q / tokens.shape[-1] ** 0.5, dim=1)
        return (a.unsqueeze(-1) * tokens).sum(1)


class IncidentEncoder(nn.Module):
    def __init__(self, cfg: EncoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d, P = cfg.width, len(cfg.planes)
        self.conv = nn.Sequential(
            nn.Conv1d(P, 24, 7, padding=3), nn.GroupNorm(4, 24), nn.GELU(),
            nn.Conv1d(24, 32, 5, stride=2, padding=2), nn.GroupNorm(4, 32), nn.GELU(),
            nn.Conv1d(32, d, 5, stride=2, padding=2), nn.GroupNorm(4, d), nn.GELU(),
        ) if cfg.use_conv else None
        self.conv_out = nn.Linear(2 * d, d) if cfg.use_conv else None
        self.desc = nn.Sequential(nn.Linear(cfg.n_desc, d), nn.GELU(), nn.Linear(d, d)) if cfg.use_desc else None
        self.chan = nn.Embedding(N_CH, d)
        self.tok_norm = nn.LayerNorm(d)
        self.attn = None
        if cfg.interact:
            layer = nn.TransformerEncoderLayer(d, 4, 2 * d, cfg.dropout, batch_first=True, norm_first=True)
            self.attn = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.token_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU()) if not cfg.interact else nn.Identity()
        self.pool = AttnPool(d)
        self.glob = nn.Sequential(nn.Linear(cfg.n_global, d), nn.GELU())
        self.proj = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, cfg.emb))
        self.text_proj = nn.Linear(cfg.emb, cfg.text_dim)
        self.cls = nn.Linear(cfg.emb, cfg.n_classes) if cfg.head else None
        self.register_buffer("ch_ids", torch.arange(N_CH))

    def tokens(self, planes: torch.Tensor, desc: torch.Tensor) -> torch.Tensor:
        """planes: (B, C, P, T); desc: (B, C, D) -> (B, C, width)."""
        B, C, P, T = planes.shape
        tok = self.chan(self.ch_ids)[None].expand(B, -1, -1)
        if self.conv is not None:
            h = self.conv(planes.reshape(B * C, P, T))
            h = torch.cat([h.mean(-1), h.amax(-1)], dim=-1)
            tok = tok + self.conv_out(h).reshape(B, C, -1)
        if self.desc is not None:
            tok = tok + self.desc(desc)
        tok = self.tok_norm(tok)
        return self.attn(tok) if self.attn is not None else self.token_mlp(tok)

    def forward(self, planes, desc, glob, channel_drop: float = 0.0):
        tok = self.tokens(planes, desc)
        if channel_drop > 0 and self.training:
            keep = (torch.rand(tok.shape[:2], device=tok.device) > channel_drop).float().unsqueeze(-1)
            tok = tok * keep
        pooled = torch.cat([self.pool(tok), self.glob(glob)], dim=-1)
        z = self.proj(pooled)
        out = {"z": F.normalize(z, dim=-1), "t": F.normalize(self.text_proj(z), dim=-1)}
        if self.cls is not None:
            out["logits"] = self.cls(z)
        return out
