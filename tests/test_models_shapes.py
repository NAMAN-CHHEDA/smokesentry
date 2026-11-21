import itertools

import pytest
import torch
from omegaconf import OmegaConf

from smokesentry.temporal.models import (
    AGGREGATOR_KINDS,
    TEMPORAL_KINDS,
    SmokeSentryHead,
    TileTemporal,
    build_head,
)

B, D, d = 2, 32, 16


@pytest.mark.parametrize("kind, agg, T",
                         list(itertools.product(TEMPORAL_KINDS, AGGREGATOR_KINDS, [1, 2, 4, 8])))
def test_head_shapes(kind, agg, T):
    torch.manual_seed(0)
    model = SmokeSentryHead(D, kind, agg, d=d).eval()
    x, dt = torch.randn(B, T, 45, D), torch.ones(B, T)
    img, tiles = model(x, dt)
    assert img.shape == (B,) and tiles.shape == (B, 45)
    assert torch.isfinite(img).all() and torch.isfinite(tiles).all()


def test_tile_temporal_output_shape():
    h = TileTemporal(D, d, "gru")(torch.randn(B, 4, 45, D), torch.ones(B, 4))
    assert h.shape == (B, 45, d)


def test_cfc_uses_timespans():
    """With the dt feature off, only CfC's timespans can make dt matter."""
    torch.manual_seed(0)
    x = torch.randn(B, 4, 45, D)
    dt_a, dt_b = torch.ones(B, 4), torch.tensor([[1.0, 5.0, 0.5, 3.0]] * B)
    with_ts = TileTemporal(D, d, "cfc", use_dt_feature=False, cfc_timespans=True).eval()
    assert not torch.allclose(with_ts(x, dt_a), with_ts(x, dt_b))
    no_ts = TileTemporal(D, d, "cfc", use_dt_feature=False, cfc_timespans=False).eval()
    assert torch.allclose(no_ts(x, dt_a), no_ts(x, dt_b))


def test_cfc_head_output_changes_with_dt():
    torch.manual_seed(0)
    model = SmokeSentryHead(D, "cfc", "transformer", d=d).eval()
    x = torch.randn(B, 4, 45, D)
    a = model(x, torch.ones(B, 4))[0]
    b = model(x, torch.tensor([[1.0, 2.0, 7.0, 1.0]] * B))[0]
    assert not torch.allclose(a, b)


def test_unknown_kinds():
    with pytest.raises(ValueError):
        TileTemporal(D, d, "transformer")
    with pytest.raises(ValueError):
        SmokeSentryHead(D, "lstm", "attention")


def test_topk_image_logit_is_mean_of_top_tile_logits():
    torch.manual_seed(0)
    model = SmokeSentryHead(D, "gru", "mean", d=d, image_pool="topk", topk=3).eval()
    img, tiles = model(torch.randn(B, 2, 45, D), torch.ones(B, 2))
    assert img.shape == (B,) and tiles.shape == (B, 45)
    assert torch.allclose(img, tiles.topk(3, dim=1).values.mean(1))


def test_topk_keeps_state_dict_and_tile_logits():
    """topk only swaps how the image logit is read out: same parameters, same tile logits."""
    torch.manual_seed(0)
    a = SmokeSentryHead(D, "lstm", "transformer", d=d).eval()
    torch.manual_seed(0)
    b = SmokeSentryHead(D, "lstm", "transformer", d=d, image_pool="topk", topk=3).eval()
    assert list(a.state_dict()) == list(b.state_dict())  # image_head is still built for topk
    b.load_state_dict(a.state_dict())
    x, dt = torch.randn(B, 3, 45, D), torch.ones(B, 3)
    assert not torch.equal(a(x, dt)[0], b(x, dt)[0])      # topk really changes the image logit
    assert torch.equal(a(x, dt)[1], b(x, dt)[1])          # tile logits are the same


def test_build_head_reads_image_pool_and_old_configs_mean_head():
    cfg = OmegaConf.create({"temporal": "none", "aggregator": "mean", "d": d, "T": 1,
                            "use_dt_feature": True, "cfc_timespans": True})
    assert build_head(cfg, D).agg.image_pool == "head"    # config saved before the flag existed
    cfg.image_pool, cfg.topk = "topk", 5
    head = build_head(cfg, D)
    assert head.agg.image_pool == "topk" and head.agg.topk == 5


def test_bad_image_pool_and_topk():
    with pytest.raises(ValueError, match="image_pool"):
        SmokeSentryHead(D, "gru", "mean", d=d, image_pool="median")
    with pytest.raises(ValueError, match="topk"):
        SmokeSentryHead(D, "gru", "mean", d=d, image_pool="topk", topk=0)
