import pandas as pd
import pytest
import torch

from smokesentry import contracts, paths
from smokesentry.eval.report_tables import group_id
from smokesentry.temporal.predict import predict_split, write_preds
from smokesentry.temporal.train import compute_loss, keep_rows, load_config, make_run_id, train


def _loss_batch(y, offset_s):
    """Batch dict for compute_loss: y [B], offset_s [B], y_tiles [B, 45] (smoke tiles where y=1)."""
    y = torch.tensor(y)
    return {"y": y, "offset_s": torch.tensor(offset_s, dtype=torch.float32),
            "y_tiles": y[:, None].expand(-1, 45).clone()}


def _logits(batch):
    n = len(batch["y"])
    return torch.zeros(n, requires_grad=True), torch.zeros(n, 45, requires_grad=True)


def test_loss_with_every_row_an_early_positive_still_backprops():
    """Regression: a batch whose rows are all positives earlier than min_pos_offset_s used to
    return a detached zeros(()) and loss.backward() raised."""
    cfg = load_config(["temporal=none"])
    assert cfg.labels.min_pos_offset_s == 180
    batch = _loss_batch([1, 1, 1], [0.0, 60.0, 179.0])
    assert not keep_rows(batch, cfg, training=True).any()
    img_logit, tile_logit = _logits(batch)
    loss = compute_loss(img_logit, tile_logit, batch, cfg, training=True)
    assert loss.requires_grad and float(loss.detach()) == 0.0
    loss.backward()
    assert float(img_logit.grad.abs().sum()) == 0.0 and float(tile_logit.grad.abs().sum()) == 0.0


def test_loss_ignores_early_positives_only_when_training():
    cfg = load_config(["temporal=none"])
    batch = _loss_batch([1, 0, 1], [10.0, -30.0, 400.0])
    assert keep_rows(batch, cfg, training=True).tolist() == [False, True, True]
    assert keep_rows(batch, cfg, training=False).all()
    img_logit, tile_logit = _logits(batch)
    train_loss = compute_loss(img_logit, tile_logit, batch, cfg, training=True)
    val_loss = compute_loss(img_logit, tile_logit, batch, cfg, training=False)
    train_loss.backward()
    assert img_logit.grad[0] == 0 and img_logit.grad[2] != 0  # early positive gets no gradient
    assert float(val_loss.detach()) != float(train_loss.detach())


def test_config_merge_and_run_id():
    cfg = load_config(["temporal=cfc", "T=8", "encoder_id=fake-mnv3l", "seed=2"])
    assert cfg.temporal == "cfc" and cfg.T == 8 and cfg.cfc_timespans is True
    assert cfg.pos_weight_img == 1.0 and cfg.pos_weight_tile == 40
    assert make_run_id(cfg, "20261101") == "temporal-cfc-fake-mnv3l-T8-s2-20261101"
    assert load_config(["temporal=none"]).T == 1
    abl = load_config(["temporal=cfc", "T=8", "encoder_id=fake-mnv3l", "seed=2", "run_tag=nots"])
    assert make_run_id(abl, "20261101") == "temporal-cfc-fake-mnv3l-T8-nots-s2-20261101"
    assert group_id(make_run_id(abl, "20261101")) == "temporal-cfc-fake-mnv3l-T8-nots"
    with pytest.raises(ValueError, match="unknown temporal kind"):
        load_config(["temporal=xyz"])


@pytest.mark.parametrize("kind, encoder_id", [("cfc", "fake-mnv3l"), ("lstm", "fake-dinov2s")])
def test_smoke_train_then_predict(fake_root, tmp_path, kind, encoder_id):
    cfg = load_config([f"temporal={kind}", "T=4", f"encoder_id={encoder_id}"])
    run = train(cfg, fake_root, tmp_path / "runs", smoke_test=True)
    assert (run / "best.pt").is_file() and (run / "config.yaml").is_file()
    log = pd.read_csv(run / "train_log.csv")
    assert list(log.columns) == ["epoch", "train_loss", "val_loss", "val_ap", "val_f1", "lr",
                                 "seconds"]
    assert len(log) == 2
    saved = torch.load(run / "best.pt", weights_only=False)
    assert saved["config"]["git_commit"]
    df = predict_split(run, "test", fake_root)
    out = write_preds(df, run, "test", fake_root)
    frames = pd.read_parquet(paths.frame_index_path(fake_root))
    contracts.validate_preds(pd.read_parquet(out), frames[frames["split"] == "test"])
