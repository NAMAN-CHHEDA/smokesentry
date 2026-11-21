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
TEMPORAL_INPUTS = ("feats", "delta", "both")
IMAGE_POOLS = ("head", "topk")  # head: MLP on the pooled token; topk: mean of top-k tile logits


def frame_deltas(x: torch.Tensor) -> torch.Tensor:
    """x [B, T, 45, D] -> feats_t - feats_{t-1} along T, zero at the first step. Same shape."""
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)


def resolve_temporal_input(value: str | None, T: int) -> str:
    """'auto' (or None) -> 'both' when T >= 2, else 'feats' (a T = 1 delta is always zero)."""
    if value in (None, "auto"):
        return "both" if int(T) >= 2 else "feats"
    if value not in TEMPORAL_INPUTS:
        raise ValueError(f"temporal_input must be one of {TEMPORAL_INPUTS} or auto, got {value}")
    return value


class TileTemporal(nn.Module):
    """One shared sequence model applied to each tile's last T feature vectors.

    temporal_input: "feats" (the cached features), "delta" (feats_t - feats_{t-1}, zero at the
    first step) or "both" (concatenated), each LayerNorm-ed separately.
    """

    def __init__(self, d_in: int, d: int = 128, kind: str = "lstm",
                 use_dt_feature: bool = True, cfc_timespans: bool = True,
                 temporal_input: str = "feats") -> None:
        super().__init__()
        if temporal_input not in TEMPORAL_INPUTS:
            raise ValueError(temporal_input)
        self.kind, self.use_dt, self.cfc_ts = kind, use_dt_feature, cfc_timespans
        self.temporal_input = temporal_input
        self.norm = nn.LayerNorm(d_in)
        self.norm_delta = nn.LayerNorm(d_in) if temporal_input != "feats" else None
        d_feat = d_in * (2 if temporal_input == "both" else 1)
        self.proj = nn.Sequential(nn.Linear(d_feat + int(use_dt_feature), d), nn.GELU())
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
        B, T, N, _ = x.shape
        if self.temporal_input == "feats":
            z = self.norm(x)
        elif self.temporal_input == "delta":
            z = self.norm_delta(frame_deltas(x))
        else:
            z = torch.cat([self.norm(x), self.norm_delta(frame_deltas(x))], dim=-1)
        D = z.shape[-1]
        z = z.permute(0, 2, 1, 3).reshape(B * N, T, D)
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
    """Mixes information across the 45 tiles; returns image logit [B] and tile logits [B, 45].

    image_pool "head" (default): the image logit comes from an MLP on the pooled token. "topk"
    (N-6 fallback d): it is the mean of the topk largest tile logits instead, so the frame score
    is tied to the tile scores. image_head is still built then (unused) so initialisation and
    state_dict keys match the default.
    """

    def __init__(self, d: int = 128, kind: str = "transformer", layers: int = 2,
                 heads: int = 4, n_tiles: int = N_TILES, dropout: float = 0.1,
                 image_pool: str = "head", topk: int = 3) -> None:
        super().__init__()
        if image_pool not in IMAGE_POOLS:
            raise ValueError(f"image_pool must be one of {IMAGE_POOLS}, got {image_pool}")
        if int(topk) < 1:
            raise ValueError("topk must be >= 1")
        self.kind, self.image_pool, self.topk = kind, image_pool, int(topk)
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
        tile_logit = self.tile_head(tiles).squeeze(-1)                      # [B, 45]
        if self.image_pool == "topk":
            k = min(self.topk, tile_logit.shape[1])
            return tile_logit.topk(k, dim=1).values.mean(1), tile_logit
        return self.image_head(g).squeeze(-1), tile_logit


class SmokeSentryHead(nn.Module):
    """TileTemporal + CrossTileAggregator. forward(x [B, T, 45, D], dt [B, T]) ->
    (image logit [B], tile logits [B, 45])."""

    def __init__(self, d_in: int, temporal: str, aggregator: str = "transformer", d: int = 128,
                 image_pool: str = "head", topk: int = 3, **kw) -> None:
        super().__init__()
        self.temporal = TileTemporal(d_in, d, temporal, **kw)
        self.agg = CrossTileAggregator(d, aggregator, image_pool=image_pool, topk=topk)

    def forward(self, x: torch.Tensor, dt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.agg(self.temporal(x, dt))


def build_head(cfg, d_in: int) -> SmokeSentryHead:
    """SmokeSentryHead from a temporal config (keys temporal, aggregator, d, use_dt_feature,
    cfc_timespans, temporal_input, image_pool, topk). Configs saved before temporal_input
    existed mean "feats"; before image_pool existed, "head"."""
    return SmokeSentryHead(d_in, cfg.temporal, cfg.aggregator, cfg.d,
                           image_pool=str(cfg.get("image_pool", "head")),
                           topk=int(cfg.get("topk", 3)),
                           use_dt_feature=bool(cfg.use_dt_feature),
                           cfc_timespans=bool(cfg.cfc_timespans),
                           temporal_input=resolve_temporal_input(
                               cfg.get("temporal_input", "feats"), int(cfg.T)))
