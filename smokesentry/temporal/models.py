"""Temporal model per tile, cross-tile aggregator and heads (design doc section 8.3).

Fairness rule: every temporal model receives the time gap as an input feature
(use_dt_feature=True), and CfC additionally uses it as its integration time (cfc_timespans).
Ablation E3 turns each of these off.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from ncps.torch import CfC

from smokesentry.data.tiling import N_TILES

TEMPORAL_KINDS = ("none", "lstm", "gru", "cfc")
AGGREGATOR_KINDS = ("transformer", "mean", "max")


class TileTemporal(nn.Module):
    """One shared sequence model applied to each tile's last T feature vectors."""

    def __init__(self, d_in: int, d: int = 128, kind: str = "lstm",
                 use_dt_feature: bool = True, cfc_timespans: bool = True) -> None:
        super().__init__()
        self.kind, self.use_dt, self.cfc_ts = kind, use_dt_feature, cfc_timespans
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Sequential(nn.Linear(d_in + int(use_dt_feature), d), nn.GELU())
        if kind == "lstm":
            self.rnn = nn.LSTM(d, d, batch_first=True)
        elif kind == "gru":
            self.rnn = nn.GRU(d, d, batch_first=True)
        elif kind == "cfc":
            self.rnn = CfC(d, d, batch_first=True, return_sequences=False)
        elif kind == "none":
            self.rnn = None
        else:
            raise ValueError(kind)

    def forward(self, x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """x [B, T, 45, D], dt [B, T] in minutes  ->  [B, 45, d]."""
        B, T, N, D = x.shape
        z = self.norm(x).permute(0, 2, 1, 3).reshape(B * N, T, D)
        dtt = dt.repeat_interleave(N, dim=0)                 # [B*45, T], same order as z
        if self.use_dt:
            z = torch.cat([z, dtt.unsqueeze(-1)], dim=-1)
        z = self.proj(z)                                     # [B*45, T, d]
        if self.kind == "none":
            h = z[:, -1]
        elif self.kind == "cfc":
            # ncps squeezes timespans[:, t]; a [B*45, T] tensor would become [B*45] and fail to
            # broadcast against [B*45, d], so pass it expanded to [B*45, T, d].
            ts = dtt.unsqueeze(-1).expand(-1, -1, z.shape[-1]) if self.cfc_ts else None
            h, _ = self.rnn(z, timespans=ts)
        else:
            out, _ = self.rnn(z)
            h = out[:, -1]
        return h.reshape(B, N, -1)


class CrossTileAggregator(nn.Module):
    """Mixes information across the 45 tiles; returns image logit [B] and tile logits [B, 45]."""

    def __init__(self, d: int = 128, kind: str = "transformer", layers: int = 2,
                 heads: int = 4, n_tiles: int = N_TILES, dropout: float = 0.1) -> None:
        super().__init__()
        self.kind = kind
        if kind == "transformer":
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.pos = nn.Parameter(torch.zeros(1, n_tiles + 1, d))
            nn.init.trunc_normal_(self.cls, std=0.02)
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=4 * d, dropout=dropout,
                                               batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        elif kind not in AGGREGATOR_KINDS:
            raise ValueError(kind)
        self.tile_head = nn.Linear(d, 1)
        self.image_head = nn.Sequential(nn.Linear(d, 256), nn.ReLU(),
                                        nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """h [B, 45, d] -> (image logit [B], tile logits [B, 45])."""
        if self.kind == "transformer":
            z = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], dim=1) + self.pos
            z = self.enc(z)
            g, tiles = z[:, 0], z[:, 1:]
        elif self.kind == "mean":
            g, tiles = h.mean(1), h
        elif self.kind == "max":
            g, tiles = h.max(1).values, h
        else:
            raise ValueError(self.kind)
        return self.image_head(g).squeeze(-1), self.tile_head(tiles).squeeze(-1)


class SmokeSentryHead(nn.Module):
    """TileTemporal + CrossTileAggregator. forward(x [B, T, 45, D], dt [B, T]) ->
    (image logit [B], tile logits [B, 45])."""

    def __init__(self, d_in: int, temporal: str, aggregator: str = "transformer", d: int = 128,
                 **kw) -> None:
        super().__init__()
        self.temporal = TileTemporal(d_in, d, temporal, **kw)
        self.agg = CrossTileAggregator(d, aggregator)

    def forward(self, x: torch.Tensor, dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.agg(self.temporal(x, dt))


def build_head(cfg, d_in: int) -> SmokeSentryHead:
    """SmokeSentryHead from a temporal config (keys temporal, aggregator, d, use_dt_feature,
    cfc_timespans)."""
    return SmokeSentryHead(d_in, cfg.temporal, cfg.aggregator, cfg.d,
                           use_dt_feature=bool(cfg.use_dt_feature),
                           cfc_timespans=bool(cfg.cfc_timespans))
