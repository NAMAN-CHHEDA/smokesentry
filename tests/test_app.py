import pytest
from fastapi.testclient import TestClient

from smokesentry.app.server import create_app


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
