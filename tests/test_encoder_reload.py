"""DINOv2 vs MobileNetV3 checkpoint reload (load_encoder_run pretrained choice)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from smokesentry.encoder.extract_features import (
    encoder_pretrained_for_reload,
    load_encoder_run,
)
from smokesentry.encoder.models import (
    DINO_ENCODER_NAMES,
    DinoV2Tile,
    MobileNetV3Tile,
    TileClassifier,
    _OfflineDinoBackbone,
    build_encoder,
)


def _save_run(tmp_path: Path, name: str, *, pretrained: bool, smoke: bool,
              enc: torch.nn.Module) -> Path:
    run = tmp_path / f"encoder-{name}-s0-20261123"
    run.mkdir(parents=True)
    OmegaConf.save(
        OmegaConf.create({
            "name": name, "pretrained": pretrained, "smoke_test": smoke, "seed": 0,
        }),
        run / "config.yaml",
    )
    clf = TileClassifier(enc)
    torch.save({"state_dict": clf.state_dict()}, run / "best.pt")
    return run


def test_reload_pretrained_dino_production_requests_hub():
    cfg = OmegaConf.create({"name": "dinov2s-frozen", "pretrained": True, "smoke_test": False})
    assert encoder_pretrained_for_reload(cfg) is True
    cfg_ft = OmegaConf.create({"name": "dinov2s-ft4", "pretrained": True})
    assert encoder_pretrained_for_reload(cfg_ft) is True
    assert set(DINO_ENCODER_NAMES) == {"dinov2s-frozen", "dinov2s-ft4"}


def test_reload_pretrained_mnv3l_unchanged_false():
    cfg = OmegaConf.create({"name": "mnv3l", "pretrained": True, "smoke_test": False})
    assert encoder_pretrained_for_reload(cfg) is False


def test_reload_pretrained_smoke_or_explicit_false_keeps_offline():
    assert encoder_pretrained_for_reload(OmegaConf.create({
        "name": "dinov2s-frozen", "pretrained": True, "smoke_test": True,
    })) is False
    assert encoder_pretrained_for_reload(OmegaConf.create({
        "name": "dinov2s-frozen", "pretrained": False, "smoke_test": False,
    })) is False
    assert encoder_pretrained_for_reload(OmegaConf.create({
        "name": "mnv3l", "pretrained": False,
    })) is False


def test_load_encoder_run_dino_production_calls_build_with_pretrained_true(
        tmp_path: Path, monkeypatch):
    """Production DINOv2 must not silently rebuild the offline stub."""
    stub = build_encoder("dinov2s-frozen", pretrained=False)
    run = _save_run(tmp_path, "dinov2s-frozen", pretrained=True, smoke=False, enc=stub)
    calls: list[tuple[str, bool]] = []

    def fake_build(name: str, pretrained: bool = True):
        calls.append((name, pretrained))
        # Return offline stub so CI never hits torch.hub / the network.
        return build_encoder(name, pretrained=False)

    monkeypatch.setattr(
        "smokesentry.encoder.extract_features.build_encoder", fake_build)
    clf, cfg = load_encoder_run(run, "cpu")
    assert calls == [("dinov2s-frozen", True)]
    assert cfg.name == "dinov2s-frozen"
    assert isinstance(clf.encoder, DinoV2Tile)


def test_load_encoder_run_mnv3l_still_uses_pretrained_false(tmp_path: Path, monkeypatch):
    enc = MobileNetV3Tile(pretrained=False)
    run = _save_run(tmp_path, "mnv3l", pretrained=True, smoke=False, enc=enc)
    calls: list[tuple[str, bool]] = []

    def fake_build(name: str, pretrained: bool = True):
        calls.append((name, pretrained))
        return MobileNetV3Tile(pretrained=False)

    monkeypatch.setattr(
        "smokesentry.encoder.extract_features.build_encoder", fake_build)
    clf, _ = load_encoder_run(run, "cpu")
    assert calls == [("mnv3l", False)]
    assert isinstance(clf.encoder, MobileNetV3Tile)


def test_load_encoder_run_dino_smoke_keeps_offline_stub(tmp_path: Path):
    stub = build_encoder("dinov2s-frozen", pretrained=False)
    run = _save_run(tmp_path, "dinov2s-frozen", pretrained=False, smoke=True, enc=stub)
    clf, _ = load_encoder_run(run, "cpu")
    assert isinstance(clf.encoder.backbone, _OfflineDinoBackbone)


def test_load_encoder_run_dino_hub_failure_is_clear(tmp_path: Path, monkeypatch):
    stub = build_encoder("dinov2s-frozen", pretrained=False)
    run = _save_run(tmp_path, "dinov2s-frozen", pretrained=True, smoke=False, enc=stub)

    def boom(name: str, pretrained: bool = True):
        raise OSError("hub unavailable")

    monkeypatch.setattr("smokesentry.encoder.extract_features.build_encoder", boom)
    with pytest.raises(RuntimeError, match="real DINOv2 backbone"):
        load_encoder_run(run, "cpu")
