"""Two-stage YOLO11s training with Ultralytics (tasks MV-2, MV-5; design doc section 8.4).

python -m smokesentry.detector.train --config dfire|figlib [--data-root DIR] [--runs-root runs]
    [--smoke-test] [key=value ...]

Stage 1 (dfire): COCO-pretrained yolo11s.pt on D-Fire at 640, then val on the D-Fire test split.
Stage 2 (figlib): fine-tune the stage-1 best.pt on FIgLib boxes at 1024.
--smoke-test trains yolo11n from its yaml (no weight download) for 1 epoch on 20 fake frames.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from smokesentry import paths
from smokesentry.data.build_index import load_frame_index
from smokesentry.data.tiling import IMG_H, IMG_W, TILE, tile_origin
from smokesentry.detector.prepare_dfire import render_data_yaml
from smokesentry.utils import get_git_commit, now_utc_iso, seed_everything


def load_config(name: str, overrides: list[str] | None = None) -> DictConfig:
    path = paths.configs_dir() / "detector" / f"{name}.yaml"
    return OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(list(overrides or [])))


def build_smoke_dataset(root: str | Path | None, n_images: int) -> Path:
    """Tiny YOLO dataset from fake processed frames (positives: one box over tiles 20 + 21).

    Only meaningful on scripts/make_fake_data.py output. Returns the data yaml path.
    """
    frames = load_frame_index(root)
    pos = frames[frames["label"] == 1].iloc[: n_images // 2]
    neg = frames[frames["label"] == 0].iloc[: n_images - len(pos)]
    sel = pd.concat([pos, neg])
    (y0, x0), (_, x1) = tile_origin(20), tile_origin(21)
    box = ((x0 + x1 + TILE) / 2 / IMG_W, (y0 + TILE / 2) / IMG_H, (x1 + TILE - x0) / IMG_W,
           TILE / IMG_H)
    out = paths.yolo_dir("smoke", root)
    for i, row in enumerate(sel.itertuples(index=False)):
        sub = "val" if i % 5 == 0 else "train"
        stem = f"{row.fire_id}__{row.offset_s}"
        img = out / "images" / sub / f"{stem}.jpg"
        lbl = out / "labels" / sub / f"{stem}.txt"
        img.parent.mkdir(parents=True, exist_ok=True)
        lbl.parent.mkdir(parents=True, exist_ok=True)
        img.write_bytes(paths.resolve(row.proc_path, root).read_bytes())
        lbl.write_text("0 " + " ".join(f"{v:.6f}" for v in box) + "\n" if row.label else "",
                       encoding="utf-8")
    return render_data_yaml(paths.configs_dir() / "detector" / "figlib_data.yaml",
                            out / "smoke_data.yaml", out)


def _detection_metrics(model, metrics) -> dict:
    """Overall mAP50 plus per-class numbers, whatever this Ultralytics build exposes."""
    blob: dict = {}
    results = getattr(metrics, "results_dict", None)
    if isinstance(results, dict):
        blob["results"] = {k: float(v) for k, v in results.items()}
    box = getattr(metrics, "box", None)
    if box is not None and hasattr(box, "map50"):
        blob["map50"] = float(box.map50)
    per_class = {}
    if box is not None and hasattr(box, "class_result"):
        for index, name in (getattr(model, "names", {}) or {}).items():
            try:
                precision, recall, ap50, ap = box.class_result(int(index))
            except (AttributeError, IndexError, TypeError, ValueError):
                continue
            per_class[str(name)] = {
                "precision": float(precision), "recall": float(recall),
                "map50": float(ap50), "map": float(ap),
            }
    if per_class:
        blob["per_class"] = per_class
    return blob


def _same_epoch_budget(run: Path, epochs: int) -> bool:
    """True when Ultralytics args.yaml in this folder was trained for the same epoch count."""
    args_yaml = Path(run) / "args.yaml"
    if not args_yaml.is_file():
        return False
    saved = OmegaConf.load(args_yaml)
    return int(saved.get("epochs", -1)) == int(epochs)


def train_stage(cfg: DictConfig, data_root: str | Path | None = None,
                runs_root: str | Path | None = None, smoke_test: bool = False,
                force: bool = False) -> Path:
    """Run one Ultralytics training stage; returns runs/{run_name}-s{seed}.

    A real run with DONE and smokesentry_meta.json is not trained again. TRAIN_DONE without
    DONE means validation was interrupted, so only the test eval is repeated. last.pt without
    TRAIN_DONE is resumed.
    """
    seed_everything(int(cfg.seed))
    runs = paths.runs_dir(runs_root).resolve()
    name = f"{cfg.run_name}-s{cfg.seed}" + ("-smoke" if smoke_test else "")
    run = runs / name
    meta_path = run / "smokesentry_meta.json"
    weights = run / "weights" / "best.pt"
    if (not smoke_test and not force and (run / "DONE").is_file() and meta_path.is_file()
            and weights.is_file()):
        print(f"detector already finished: {run}")
        return run

    from ultralytics import YOLO  # heavy import, only when training

    if smoke_test:
        st = cfg.smoke_test
        data_yaml = build_smoke_dataset(data_root, int(st.n_images))
        model = YOLO(str(st.model))
        model.train(data=str(data_yaml), seed=int(cfg.seed), project=str(runs), name=name,
                    exist_ok=True, epochs=int(st.epochs), imgsz=int(st.imgsz), batch=int(st.batch),
                    workers=0, plots=False, amp=False, device="cpu")
    else:
        data_yaml = paths.yolo_dir(cfg.dataset, data_root) / f"{cfg.dataset}_data.yaml"
        if not data_yaml.is_file():
            raise FileNotFoundError(f"{data_yaml} missing: run prepare_dfire / figlib_to_yolo")
        train_done = run / "TRAIN_DONE"
        last = run / "weights" / "last.pt"
        best = run / "weights" / "best.pt"
        if not force and train_done.is_file() and best.is_file():
            print(f"detector weights already trained, evaluating: {run}")
            model = YOLO(str(best))
        elif not force and last.is_file() and _same_epoch_budget(run, int(cfg.epochs)):
            print(f"resuming detector: {run}")
            model = YOLO(str(last))
            model.train(resume=True)
            train_done.write_text(now_utc_iso() + "\n", encoding="utf-8")
        else:
            model = YOLO(str(cfg.model))
            kwargs = dict(epochs=int(cfg.epochs), imgsz=int(cfg.imgsz), batch=int(cfg.batch),
                          patience=int(cfg.patience))
            if cfg.get("workers") is not None:
                kwargs["workers"] = int(cfg.workers)
            if cfg.lr0 is not None:
                kwargs["lr0"] = float(cfg.lr0)
            model.train(data=str(data_yaml), seed=int(cfg.seed), project=str(runs), name=name,
                        exist_ok=True, **kwargs)
            train_done.write_text(now_utc_iso() + "\n", encoding="utf-8")
    meta = {"config": OmegaConf.to_container(cfg, resolve=True), "smoke_test": smoke_test,
            "data_yaml": str(data_yaml), "git_commit": get_git_commit(),
            "created_utc": now_utc_iso()}
    if cfg.get("eval_split") and not smoke_test:
        metrics = model.val(data=str(data_yaml), split=str(cfg.eval_split))
        meta[f"val_{cfg.eval_split}"] = _detection_metrics(model, metrics)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not smoke_test:
        (run / "DONE").write_text(now_utc_iso() + "\n", encoding="utf-8")
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="dfire", choices=["dfire", "figlib"])
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--force", action="store_true", help="train again even if DONE exists")
    args, overrides = ap.parse_known_args(argv)
    bad = [o for o in overrides if "=" not in o]
    if bad:
        ap.error(f"unrecognized arguments: {bad} (overrides must be key=value)")
    run = train_stage(load_config(args.config, overrides), args.data_root, args.runs_root,
                      args.smoke_test, args.force)
    print(f"run saved to {run}")


if __name__ == "__main__":
    main()
