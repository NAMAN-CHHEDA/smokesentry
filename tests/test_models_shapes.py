import itertools

import pytest
import torch

from smokesentry.temporal.models import (
    AGGREGATOR_KINDS,
    TEMPORAL_KINDS,
    SmokeSentryHead,
    TileTemporal,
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
