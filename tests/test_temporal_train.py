import pandas as pd
import pytest
import torch

from smokesentry import contracts, paths
from smokesentry.eval.report_tables import group_id
from smokesentry.temporal.predict import predict_split, write_preds
from smokesentry.temporal.train import load_config, make_run_id, train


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
