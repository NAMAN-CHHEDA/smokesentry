"""Replay app: a thin FastAPI viewer over C1, C5, C6 and C7 files (design doc section 11, C9).

python -m uvicorn smokesentry.app.server:app --reload --port 8000      # uses $SMOKESENTRY_DATA
python -m smokesentry.app.server --data-root <data-root>/fake --runs-root <data-root>/fake/runs

Replay mode only reads files; it never runs a model.
"""

from __future__ import annotations

import argparse
import asyncio
import re
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from omegaconf import OmegaConf

from smokesentry import paths
from smokesentry.data.tiling import COLS, IMG_H, IMG_W, N_TILES, ROWS, STRIDE, TILE
from smokesentry.temporal.alarm import alarm_mask, first_alarm_offset

STATIC_DIR = Path(__file__).parent / "static"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class Store:
    """Resolves files under the data root and runs root; caches C1 and C5/C6 tables by mtime."""

    def __init__(self, data_root: str | Path | None, runs_root: str | Path | None) -> None:
        self._data_root, self._runs_root = data_root, runs_root
        self._cache: dict[Path, tuple[float, pd.DataFrame]] = {}

    @property
    def data_root(self) -> Path:
        return paths.data_root(self._data_root)

    @property
    def runs_root(self) -> Path:
        return paths.runs_dir(self._runs_root)

    def _read(self, path: Path) -> pd.DataFrame:
        mtime = path.stat().st_mtime
        hit = self._cache.get(path)
        if hit is None or hit[0] != mtime:
            self._cache[path] = (mtime, pd.read_parquet(path))
        return self._cache[path][1]

    def frames(self) -> pd.DataFrame:
        path = paths.frame_index_path(self.data_root)
        if not path.is_file():
            raise HTTPException(503, f"no frame index at {path}")
        return self._read(path)

    def fire_frames(self, fire_id: str) -> pd.DataFrame:
        df = self.frames()
        g = df[df["fire_id"] == fire_id]
        if g.empty:
            raise HTTPException(404, f"unknown fire {fire_id}")
        return g.sort_values("offset_s")

    def run_dir(self, run_id: str) -> Path:
        if not RUN_ID_RE.match(run_id):
            raise HTTPException(400, "bad run id")
        run = self.runs_root / run_id
        if not run.is_dir():
            raise HTTPException(404, f"unknown run {run_id}")
        return run

    def run_table(self, run_id: str, fire_id: str, kind: str = "preds") -> pd.DataFrame:
        """Rows of one fire from runs/{run_id}/{kind}_{split}.parquet (kind: preds|detections)."""
        split = str(self.fire_frames(fire_id)["split"].iloc[0])
        path = self.run_dir(run_id) / f"{kind}_{split}.parquet"
        if not path.is_file():
            raise HTTPException(404, f"{run_id} has no {path.name}")
        df = self._read(path)
        return df[df["fire_id"] == fire_id].sort_values("offset_s")


def _alarm_defaults() -> tuple[float, int]:
    cfg = OmegaConf.load(paths.configs_dir() / "eval.yaml")
    return float(cfg.alarm.theta), int(cfg.alarm.k)


def create_app(data_root: str | Path | None = None,
               runs_root: str | Path | None = None) -> FastAPI:
    """Build the app. Roots default to $SMOKESENTRY_DATA and <repo>/runs."""
    store = Store(data_root, runs_root)
    default_theta, default_k = _alarm_defaults()
    app = FastAPI(title="SmokeSentry replay", version="0.1.0")
    app.state.store = store

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/api/grid")
    def grid() -> dict:
        """Tile geometry from smokesentry.data.tiling, so the page never retypes it."""
        return {"img_h": IMG_H, "img_w": IMG_W, "tile": TILE, "stride": STRIDE, "rows": ROWS,
                "cols": COLS, "n_tiles": N_TILES}

    @app.get("/api/runs")
    def runs() -> list[dict]:
        """Run folders with C5 files (helper for the page's run picker)."""
        root = store.runs_root
        if not root.is_dir():
            return []
        out = []
        for d in sorted(p for p in root.iterdir() if p.is_dir()):
            splits = sorted(p.stem.removeprefix("preds_") for p in d.glob("preds_*.parquet"))
            dets = sorted(p.stem.removeprefix("detections_")
                          for p in d.glob("detections_*.parquet"))
            if splits or dets or (d / "heatmaps").is_dir():
                out.append({"run_id": d.name, "pred_splits": splits, "det_splits": dets,
                            "has_heatmaps": (d / "heatmaps").is_dir()})
        return out

    @app.get("/api/fires")
    def fires(split: str | None = Query(None)) -> list[dict]:
        df = store.frames()
        if split:
            df = df[df["split"] == split]
        out = []
        for fire_id, g in df.groupby("fire_id", sort=True):
            pos = g.loc[g["label"] == 1, "offset_s"]
            out.append({"fire_id": fire_id, "camera": str(g["camera"].iloc[0]),
                        "n_frames": int(len(g)),
                        "first_pos_offset": int(pos.min()) if len(pos) else None})
        return out

    @app.get("/api/fires/{fire_id}/timeline")
    def timeline(fire_id: str, run_id: str | None = None, theta: float | None = None,
                 k: int | None = None) -> dict:
        th = default_theta if theta is None else theta
        kk = default_k if k is None else k
        if run_id is None:
            g = store.fire_frames(fire_id)
            return {"offsets": g["offset_s"].astype(int).tolist(), "p_smoke": None,
                    "labels": g["label"].astype(int).tolist(), "alarm_offset": None,
                    "theta": th, "k": kk}
        p = store.run_table(run_id, fire_id)
        offs, ps = p["offset_s"].to_numpy(), p["p_smoke"].to_numpy(np.float64)
        return {"offsets": offs.astype(int).tolist(), "p_smoke": ps.round(6).tolist(),
                "labels": p["label"].astype(int).tolist(),
                "alarm_offset": first_alarm_offset(ps, offs, th, kk), "theta": th, "k": kk}

    @app.get("/api/frames/{fire_id}/{offset_s}/image")
    def frame_image(fire_id: str, offset_s: int) -> FileResponse:
        g = store.fire_frames(fire_id)
        row = g[g["offset_s"] == offset_s]
        if row.empty:
            raise HTTPException(404, "unknown frame")
        path = paths.resolve(row["proc_path"].iloc[0], store.data_root)
        if not path.is_file():
            raise HTTPException(404, f"processed frame missing: {path.name}")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/frames/{fire_id}/{offset_s}/overlays")
    def overlays(fire_id: str, offset_s: int, run_id: str | None = None,
                 det_run: str | None = None, xai_run: str | None = None) -> dict:
        p_tiles, boxes, heatmap_url = None, [], None
        if run_id:
            p = store.run_table(run_id, fire_id)
            row = p[p["offset_s"] == offset_s]
            if not row.empty:
                p_tiles = np.asarray(row["p_tiles"].iloc[0], np.float64).round(6).tolist()
        if det_run:
            d = store.run_table(det_run, fire_id, "detections")
            row = d[d["offset_s"] == offset_s]
            if not row.empty:
                boxes = [np.asarray(b, np.float64).round(3).tolist() for b in row["boxes"].iloc[0]]
        if xai_run and paths.heatmap_path(store.run_dir(xai_run), fire_id, offset_s).is_file():
            heatmap_url = f"/api/heatmaps/{xai_run}/{fire_id}/{offset_s}.png"
        return {"p_tiles": p_tiles, "boxes": boxes, "heatmap_url": heatmap_url}

    @app.get("/api/heatmaps/{xai_run}/{fire_id}/{offset_s}.png")
    def heatmap(xai_run: str, fire_id: str, offset_s: int) -> FileResponse:
        store.fire_frames(fire_id)  # validates the fire id
        path = paths.heatmap_path(store.run_dir(xai_run), fire_id, offset_s)
        if not path.is_file():
            raise HTTPException(404, "no heatmap")
        return FileResponse(path, media_type="image/png")

    @app.websocket("/api/replay/{fire_id}")
    async def replay(ws: WebSocket, fire_id: str, run_id: str, speed: float = 10.0,
                     theta: float | None = None, k: int | None = None) -> None:
        """One message per frame in time order: {offset_s, p_smoke, alarm}. speed 10 = one
        simulated minute every 6 s (the wait is the real gap divided by speed)."""
        await ws.accept()
        try:
            p = store.run_table(run_id, fire_id)
        except HTTPException as e:
            await ws.send_json({"error": e.detail})
            await ws.close()
            return
        th = default_theta if theta is None else theta
        kk = default_k if k is None else k
        offs, ps = p["offset_s"].to_numpy(), p["p_smoke"].to_numpy(np.float64)
        alarm = alarm_mask(ps, th, kk)
        try:
            for i, (o, pv) in enumerate(zip(offs, ps, strict=True)):
                if i > 0:
                    await asyncio.sleep(max(0.0, float(o - offs[i - 1]) / max(speed, 1e-6)))
                await ws.send_json({"offset_s": int(o), "p_smoke": round(float(pv), 6),
                                    "alarm": bool(alarm[i])})
            await ws.close()
        except WebSocketDisconnect:
            return

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


app = create_app()


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    uvicorn.run(create_app(args.data_root, args.runs_root), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
