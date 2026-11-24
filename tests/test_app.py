import io
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from smokesentry import paths
from smokesentry.app.server import STATIC_DIR, create_app
from smokesentry.contracts import (
    validate_detections,
    validate_frame_index,
    validate_heatmap,
    validate_metrics,
    validate_preds,
)
from smokesentry.data.tiling import IMG_H, IMG_W, N_TILES
from smokesentry.eval.run_eval import compute_metrics


@pytest.fixture(scope="module")
def client(fake_root, fake_runs):
    return TestClient(create_app(fake_root, fake_runs))


@pytest.fixture(scope="module")
def run_id(fake_module):
    return fake_module.FAKE_BASELINE_RUN_ID


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json() == {"ok": True}


def test_fires(client):
    fires = client.get("/api/fires", params={"split": "test"}).json()
    assert len(fires) == 2
    assert set(fires[0]) == {"fire_id", "camera", "n_frames", "first_pos_offset"}
    assert fires[0]["first_pos_offset"] == 0 and fires[0]["n_frames"] == 18
    assert len(client.get("/api/fires").json()) == 6


def test_timeline(client, run_id):
    fire = client.get("/api/fires", params={"split": "test"}).json()[0]["fire_id"]
    t = client.get(f"/api/fires/{fire}/timeline", params={"run_id": run_id}).json()
    assert set(t) == {"offsets", "p_smoke", "labels", "alarm_offset", "theta", "k"}
    assert len(t["offsets"]) == len(t["p_smoke"]) == len(t["labels"]) == 18
    assert t["offsets"] == sorted(t["offsets"])
    assert t["alarm_offset"] is None or t["alarm_offset"] >= 0
    bare = client.get(f"/api/fires/{fire}/timeline").json()
    assert bare["p_smoke"] is None and len(bare["offsets"]) == 18
    assert client.get("/api/fires/nope/timeline").status_code == 404
    assert client.get(f"/api/fires/{fire}/timeline", params={"run_id": "x/../y"}).status_code \
        in (400, 404)


def test_frame_image_overlays_and_static(client, run_id):
    fire = client.get("/api/fires", params={"split": "test"}).json()[0]["fire_id"]
    r = client.get(f"/api/frames/{fire}/0/image")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    ov = client.get(f"/api/frames/{fire}/0/overlays", params={"run_id": run_id}).json()
    assert len(ov["p_tiles"]) == 45 and ov["boxes"] == [] and ov["heatmap_url"] is None
    assert client.get("/api/grid").json()["n_tiles"] == 45
    assert run_id in [r["run_id"] for r in client.get("/api/runs").json()]
    assert "SmokeSentry replay" in client.get("/").text


def test_replay_websocket(client, run_id):
    fire = client.get("/api/fires", params={"split": "test"}).json()[0]["fire_id"]
    msgs = []
    with client.websocket_connect(f"/api/replay/{fire}?run_id={run_id}&speed=1000000") as ws:
        for _ in range(18):
            msgs.append(ws.receive_json())
    assert [set(m) for m in msgs] == [{"offset_s", "p_smoke", "alarm"}] * 18
    assert [m["offset_s"] for m in msgs] == sorted(m["offset_s"] for m in msgs)


@pytest.fixture
def saved_replay(tmp_path, fake_root):
    """Synthetic saved files with real C1/C5/C6/C7 shapes and a missing-frame gap."""
    root, runs = tmp_path / "data", tmp_path / "runs"
    frames = pd.read_parquet(paths.frame_index_path(fake_root))
    fire = frames.loc[frames["split"] == "test", "fire_id"].iloc[0]
    frames = frames[frames["fire_id"] == fire].iloc[:3].copy().reset_index(drop=True)
    frames["offset_s"] = np.array([-60, 0, 120], dtype=np.int32)
    frames["label"] = np.array([0, 1, 1], dtype=np.int8)
    frames["prev_gap_s"] = np.array([np.nan, 60, 120], dtype=np.float32)
    frames["frame_id"] = fire + "/" + frames["offset_s"].astype(str)
    frames["proc_path"] = [paths.processed_frame_relpath(fire, o) for o in frames["offset_s"]]
    validate_frame_index(frames)
    paths.index_dir(root).mkdir(parents=True)
    frames.to_parquet(paths.frame_index_path(root), index=False)
    for off in frames["offset_s"]:
        image = paths.processed_frame_path(fire, off, root)
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (IMG_W, IMG_H)).save(image)
    run = paths.run_dir("saved-model", runs)
    run.mkdir(parents=True)
    preds = frames[["fire_id", "offset_s", "label"]].copy()
    preds["p_smoke"] = np.array([0.6, 0.8, 0.9], dtype=np.float32)
    preds["p_tiles"] = [np.full(N_TILES, p, np.float32) for p in preds["p_smoke"]]
    preds["run_id"], preds["seed"] = run.name, 0
    validate_preds(preds, frames)
    preds.to_parquet(paths.preds_path(run, "test"), index=False)
    detections = frames[["fire_id", "offset_s", "label"]].copy()
    detections["boxes"] = [[], [[10, 20, 30, 40, 0.8]], [[100, 200, 300, 400, 0.9]]]
    detections["max_conf"] = np.array([0, 0.8, 0.9], dtype=np.float32)
    validate_detections(detections)
    detections.to_parquet(paths.detections_path(run, "test"), index=False)
    heat = paths.heatmap_path(run, fire, 0)
    heat.parent.mkdir(parents=True)
    Image.new("L", (IMG_W, IMG_H)).save(heat)
    validate_heatmap(heat)
    return TestClient(create_app(root, runs)), root, run, fire, preds


def test_saved_shapes_and_missing_optional_heatmap(saved_replay):
    client, _, run, fire, _ = saved_replay
    image = client.get(f"/api/frames/{fire}/0/image")
    assert Image.open(io.BytesIO(image.content)).size == (1856, 1040)
    params = {"run_id": run.name, "det_run": run.name, "xai_run": run.name}
    overlay = client.get(f"/api/frames/{fire}/0/overlays", params=params).json()
    assert len(overlay["p_tiles"]) == 45
    assert overlay["boxes"] == [[10, 20, 30, 40, 0.8]]
    heat = client.get(overlay["heatmap_url"])
    assert Image.open(io.BytesIO(heat.content)).size == (1856, 1040)
    assert client.get(f"/api/frames/{fire}/-60/overlays", params=params).json() == {
        "p_tiles": [0.6] * 45, "boxes": [], "heatmap_url": None,
    }
    assert client.get(f"/api/heatmaps/{run.name}/{fire}/120.png").status_code == 404
    saved = pd.read_parquet(paths.detections_path(run, "test"))
    assert isinstance(saved["boxes"].iloc[1][0], np.ndarray)


def test_validation_operating_point_applies_to_timeline_and_replay(saved_replay):
    client, _, run, fire, preds = saved_replay
    metrics = compute_metrics(preds, split="val", threshold=0.5, theta=0.75, k=2)
    validate_metrics(metrics)
    paths.metrics_path(run, "val").write_text(json.dumps(metrics), encoding="utf-8")
    timeline = client.get(f"/api/fires/{fire}/timeline", params={"run_id": run.name}).json()
    assert (timeline["theta"], timeline["k"], timeline["alarm_offset"]) == (0.75, 2, 120)
    with client.websocket_connect(
        f"/api/replay/{fire}?run_id={run.name}&speed=1000000"
    ) as ws:
        assert [ws.receive_json()["alarm"] for _ in range(3)] == [False, False, True]
    override = client.get(f"/api/fires/{fire}/timeline", params={
        "run_id": run.name, "theta": 0.85, "k": 1,
    }).json()
    assert (override["theta"], override["k"], override["alarm_offset"]) == (0.85, 1, 120)


@pytest.mark.parametrize("run_id", [".", "..", "bad\n"])
def test_rejects_untrusted_run_ids(saved_replay, run_id):
    client, _, _, fire, _ = saved_replay
    response = client.get(f"/api/fires/{fire}/timeline", params={"run_id": run_id})
    assert response.status_code == 400


def test_missing_frames_and_runs_return_errors(saved_replay):
    client, root, run, fire, _ = saved_replay
    assert client.get(f"/api/frames/{fire}/60/overlays").status_code == 404
    assert client.get("/api/frames/unknown/0/overlays").status_code == 404
    paths.processed_frame_path(fire, 0, root).unlink()
    assert client.get(f"/api/frames/{fire}/0/image").status_code == 404
    assert client.get(f"/api/fires/{fire}/timeline", params={"run_id": "unknown"}).status_code \
        == 404
    with client.websocket_connect(f"/api/replay/{fire}?run_id=unknown") as ws:
        assert "error" in ws.receive_json()
    paths.preds_path(run, "test").unlink()
    assert client.get(f"/api/fires/{fire}/timeline", params={"run_id": run.name}).status_code \
        == 404


@pytest.mark.parametrize("params", [{"theta": -0.1}, {"theta": 1.1}, {"theta": "nan"}, {"k": 0}])
def test_rejects_invalid_alarm_parameters(saved_replay, params):
    client, _, run, fire, _ = saved_replay
    response = client.get(f"/api/fires/{fire}/timeline", params={"run_id": run.name, **params})
    assert response.status_code == 422


def test_invalid_validation_metrics_are_reported(saved_replay):
    client, _, run, fire, _ = saved_replay
    paths.metrics_path(run, "val").write_text("{}", encoding="utf-8")
    assert client.get(f"/api/fires/{fire}/timeline", params={"run_id": run.name}).status_code \
        == 503
    with client.websocket_connect(f"/api/replay/{fire}?run_id={run.name}") as ws:
        assert "invalid validation metrics" in ws.receive_json()["error"]


def test_page_run_change_and_missing_file_status():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is optional; needed only for the static page behavior test")
    script = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const elements = new Map();
const element = (id) => {
  if (!elements.has(id)) elements.set(id, {
    value: '', handlers: {}, textContent: '', style: {},
    addEventListener(name, fn) { this.handlers[name] = fn; },
  });
  return elements.get(id);
};
const context = vm.createContext({
  document: {getElementById: element},
  window: {addEventListener() {}}, URLSearchParams,
  fetch: () => new Promise(() => {}),
});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), context);
(async () => {
  element('run').value = 'second';
  element('fire').value = 'fire';
  element('theta').value = '0.4';
  element('k').value = '3';
  vm.runInContext(`
    var requested;
    getJSON = async (url) => { requested = url; return {theta: 0.75, k: 2, labels: [0]}; };
    showFrame = async () => {};
  `, context);
  await element('run').handlers.change();
  assert.equal(vm.runInContext('requested.includes("theta=")', context), false);
  assert.equal(vm.runInContext('requested.includes("k=")', context), false);
  assert.equal(element('theta').value, 0.75);
  assert.equal(element('k').value, 2);
  vm.runInContext('getJSON = async () => {throw Error("missing saved predictions")}', context);
  await element('fire').handlers.change();
  assert.match(element('status').textContent, /missing saved predictions/);
  element('frame').handlers.error();
  assert.match(element('status').textContent, /Processed frame is missing/);
})().catch((error) => { console.error(error); process.exitCode = 1; });
"""
    subprocess.run([node, "-", str(STATIC_DIR / "app.js")], input=script, text=True,
                   capture_output=True, check=True, timeout=10)
