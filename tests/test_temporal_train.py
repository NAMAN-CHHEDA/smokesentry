import pandas as pd
import pytest
import torch

from smokesentry import contracts, paths
from smokesentry.eval.report_tables import group_id
from smokesentry.temporal.predict import predict_split, write_preds
from smokesentry.temporal.train import (
    compute_loss,
    fallback_flags,
    keep_rows,
    load_config,
    make_run_id,
    pairwise_rank_loss,
    require_run_tag,
    train,
    train_sampler,
)
from smokesentry.temporal.windows import TemporalWindowDataset, fire_files_for_split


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


def test_pairwise_rank_loss_values_and_gradients():
    logit = torch.tensor([2.0, 0.0, -1.0], requires_grad=True)
    y = torch.tensor([1, 0, 0])
    loss = pairwise_rank_loss(logit, y)
    expect = torch.nn.functional.softplus(torch.tensor([-2.0, -3.0])).mean()  # pos - neg = 2, 3
    assert torch.allclose(loss, expect)
    loss.backward()
    assert logit.grad[0] < 0 and logit.grad[1] > 0 and logit.grad[2] > 0  # pos up, negs down
    # one class only: a zero that is still attached to the graph
    only_pos = torch.zeros(3, requires_grad=True)
    zero = pairwise_rank_loss(only_pos, torch.tensor([1, 1, 1]))
    assert float(zero.detach()) == 0.0
    zero.backward()


def test_rank_weight_adds_the_ranking_term_only_when_on():
    batch = _loss_batch([1, 0, 1, 0], [400.0, -30.0, 500.0, -10.0])
    img_logit, tile_logit = _logits(batch)
    img_logit = torch.tensor([1.0, -1.0, 0.5, 0.2], requires_grad=True)
    off = load_config(["temporal=none"])
    on = load_config(["temporal=none", "rank_weight=2.0", "run_tag=rank"])
    base = compute_loss(img_logit, tile_logit, batch, off, training=True)
    ranked = compute_loss(img_logit, tile_logit, batch, on, training=True)
    extra = 2.0 * pairwise_rank_loss(img_logit, batch["y"])
    assert torch.allclose(ranked, base + extra)


def test_fallback_flags_default_off_and_run_tag_guard():
    off = load_config(["temporal=none"])
    assert fallback_flags(off) == {}
    require_run_tag(off)                                  # no tag needed when nothing is on
    for override, key in [("balance_pre_post=true", "balance_pre_post"),
                          ("rank_weight=0.5", "rank_weight"),
                          ("image_pool=topk", "image_pool"),
                          ("labels.min_pos_offset_s=300", "labels.min_pos_offset_s")]:
        cfg = load_config(["temporal=none", override])
        assert key in fallback_flags(cfg)
        with pytest.raises(ValueError, match="run_tag"):
            require_run_tag(cfg)
        require_run_tag(load_config(["temporal=none", override, "run_tag=x"]))
    # topk only counts with image_pool=topk
    assert fallback_flags(load_config(["temporal=none", "topk=7"])) == {}
    assert fallback_flags(load_config(["temporal=none", "image_pool=topk", "topk=7"])) == {
        "image_pool": "topk", "topk": "7"}


def _log_without_seconds(run):
    return pd.read_csv(run / "train_log.csv").drop(columns=["seconds"])


def test_all_flags_off_reproduces_the_default_recipe(fake_root, tmp_path):
    """Spelling every N-6 flag out at its off value gives the same training run as the default."""
    default = train(load_config(["temporal=gru", "T=2", "encoder_id=fake-mnv3l"]), fake_root,
                    tmp_path / "a", smoke_test=True)
    explicit = train(load_config(["temporal=gru", "T=2", "encoder_id=fake-mnv3l",
                                  "balance_pre_post=false", "rank_weight=0.0", "image_pool=head"]),
                     fake_root, tmp_path / "b", smoke_test=True)
    pd.testing.assert_frame_equal(_log_without_seconds(default), _log_without_seconds(explicit))
    a = torch.load(default / "best.pt", weights_only=False)["state_dict"]
    b = torch.load(explicit / "best.pt", weights_only=False)["state_dict"]
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("flags", [
    ["balance_pre_post=true"], ["rank_weight=1.0"], ["image_pool=topk", "topk=5"],
    ["labels.min_pos_offset_s=300"],
    ["balance_pre_post=true", "rank_weight=1.0", "image_pool=topk"],
])
def test_each_fallback_flag_trains_and_predicts_on_fake_data(fake_root, tmp_path, flags):
    cfg = load_config(["temporal=gru", "T=2", "encoder_id=fake-mnv3l", "run_tag=fb", *flags])
    run = train(cfg, fake_root, tmp_path / "runs", smoke_test=True)
    assert "-fb-" in run.name and (run / "best.pt").is_file()
    log = pd.read_csv(run / "train_log.csv")
    assert len(log) == 2 and log["train_loss"].notna().all()
    out = write_preds(predict_split(run, "val", fake_root), run, "val", fake_root)
    frames = pd.read_parquet(paths.frame_index_path(fake_root))
    contracts.validate_preds(pd.read_parquet(out), frames[frames["split"] == "val"])


def test_training_without_a_run_tag_is_refused_for_a_fallback_flag(fake_root, tmp_path):
    cfg = load_config(["temporal=none", "encoder_id=fake-mnv3l", "rank_weight=1.0"])
    with pytest.raises(ValueError, match="run_tag"):
        train(cfg, fake_root, tmp_path / "runs", smoke_test=True)


def test_balanced_sampler_draws_both_classes_and_no_early_positives(fake_root):
    ds = TemporalWindowDataset(fire_files_for_split("fake-mnv3l", "train", fake_root), T=2)
    assert train_sampler(ds, load_config(["temporal=none"]), torch.Generator()) is None
    cfg = load_config(["temporal=none", "balance_pre_post=true", "run_tag=bal"])
    sampler = train_sampler(ds, cfg, torch.Generator().manual_seed(0))
    drawn = list(sampler)
    assert len(drawn) == len(ds)
    tab = ds.item_table()
    y, off = tab["y"][drawn], tab["offset_s"][drawn]
    early = (y == 1) & (off < cfg.labels.min_pos_offset_s)
    assert not early.any()                                # never draws what the loss ignores
    assert 0.35 < y.mean() < 0.65                         # about half positives
