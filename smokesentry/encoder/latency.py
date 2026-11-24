"""Reproducible inference latency benchmarks (design doc MP-7 / sprint M-5).

Measures **inference only** (eval mode, ``torch.no_grad``). Timed work is the forward
pass of the encoder or of encoder + temporal head. **Excluded** from timing: weight
download, model construction, checkpoint load, filesystem reads, warm-up iterations,
logging, and JSON serialization. CUDA runs synchronize before/after each timed step.

Examples::

    python -m smokesentry.encoder.latency --encoder mnv3l --device cpu
    python -m smokesentry.encoder.latency --encoder dinov2s --device cpu
    python -m smokesentry.encoder.latency --pipeline --device cpu \\
        --encoder-checkpoint runs/<enc>/best.pt --temporal-run runs/<temp>
    python -m smokesentry.encoder.latency --encoder mnv3l --smoke-test --device cpu

GPU (Ayush): use ``--device cuda --machine <label>`` with production weights; do not
overwrite an existing ``runs/latency_*.json`` (omit ``--overwrite``).
"""

from __future__ import annotations

import argparse
import json
import platform
import socket
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from smokesentry.data.tiling import N_TILES, TILE
from smokesentry.encoder.models import TileClassifier, build_encoder
from smokesentry.paths import configs_dir, runs_dir
from smokesentry.temporal.models import build_head
from smokesentry.utils import get_git_commit, now_utc_iso, seed_everything, today_yyyymmdd

SCHEMA_VERSION = 1
ENCODER_CLI_CHOICES = ("mnv3l", "dinov2s")
INCLUDED = (
    "forward pass only (eval, no_grad); CUDA synchronize around each timed iteration"
)
EXCLUDED = (
    "weight download; model construction; checkpoint I/O; filesystem reads; "
    "warm-up iterations; logging; JSON serialization"
)


class LatencyError(RuntimeError):
    """Clear, actionable failure for missing weights, CUDA, or production deps."""


def load_latency_config(overrides: dict[str, Any] | None = None):
    """Merge ``configs/encoder/latency.yaml`` with optional overrides."""
    cfg = OmegaConf.load(configs_dir() / "encoder" / "latency.yaml")
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    return cfg


def resolve_device(name: str) -> torch.device:
    """Return a torch device; raise ``LatencyError`` when CUDA is requested but missing."""
    if name == "cuda":
        if not torch.cuda.is_available():
            raise LatencyError(
                "CUDA was requested (--device cuda) but torch.cuda.is_available() is False. "
                "Run on the GPU machine or use --device cpu."
            )
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    raise LatencyError(f"Unsupported device {name!r}; use cpu or cuda.")


def sync_device(device: torch.device) -> None:
    """CUDA synchronize; no-op on CPU (kept for tests to monkeypatch)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_tile_batch(
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Synthetic tile batch for one or more frames: ``[B * N_TILES, 3, TILE, TILE]``."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    return torch.randn(batch_size * N_TILES, 3, TILE, TILE, device=device, dtype=dtype)


def latency_stats(times_ms: list[float]) -> dict[str, float]:
    """mean / std / min / max in milliseconds from timed iteration samples."""
    if not times_ms:
        raise ValueError("timed_iterations must be >= 1")
    return {
        "mean_ms": float(statistics.fmean(times_ms)),
        "std_ms": float(statistics.pstdev(times_ms)) if len(times_ms) > 1 else 0.0,
        "min_ms": float(min(times_ms)),
        "max_ms": float(max(times_ms)),
    }


@torch.no_grad()
def measure_forward(
    forward: Callable[[], Any],
    *,
    device: torch.device,
    warmup: int,
    timed: int,
) -> dict[str, float]:
    """Warm up, then time ``forward`` only. Construction/loading must be outside."""
    if warmup < 0 or timed < 1:
        raise ValueError("warmup_iterations >= 0 and timed_iterations >= 1 required")
    for _ in range(warmup):
        forward()
        sync_device(device)
    samples: list[float] = []
    for _ in range(timed):
        sync_device(device)
        t0 = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        if t0 is not None:
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            forward()
            t1.record()
            torch.cuda.synchronize(device)
            samples.append(float(t0.elapsed_time(t1)))
        else:
            start = time.perf_counter()
            forward()
            samples.append((time.perf_counter() - start) * 1000.0)
    return latency_stats(samples)


def _dtype_from_name(name: str) -> torch.dtype:
    if name in ("float32", "fp32"):
        return torch.float32
    if name in ("float16", "fp16"):
        return torch.float16
    raise LatencyError(f"Unsupported dtype {name!r}")


def _encoder_build_name(cli_name: str, cfg) -> str:
    if cli_name == "mnv3l":
        return str(cfg.encoder_name)
    if cli_name == "dinov2s":
        return str(cfg.dinov2_name)
    raise LatencyError(f"Unknown encoder {cli_name!r}; choose from {ENCODER_CLI_CHOICES}")


def _is_offline_dino(encoder: nn.Module) -> bool:
    backbone = getattr(encoder, "backbone", None)
    return backbone is not None and type(backbone).__name__ == "_OfflineDinoBackbone"


def build_encoder_for_benchmark(
    cli_name: str,
    *,
    cfg,
    smoke_test: bool,
    checkpoint: Path | None,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build encoder (eval). Production DINOv2 refuses the offline stub."""
    build_name = _encoder_build_name(cli_name, cfg)
    pretrained = False if smoke_test else True
    if smoke_test:
        pretrained = bool(cfg.smoke_test.get("pretrained", False))

    provenance: dict[str, Any] = {
        "production": not smoke_test,
        "smoke_test": smoke_test,
        "checkpoint": None,
        "backbone_run": None,
        "pretrained": pretrained,
        "build_name": build_name,
    }

    if checkpoint is not None:
        # Architecture rebuilt without download; weights come from the checkpoint.
        clf = TileClassifier(build_encoder(build_name, pretrained=False))
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        clf.load_state_dict(state)
        encoder = clf.encoder
        provenance["checkpoint"] = str(checkpoint)
        provenance["production"] = not smoke_test
    else:
        try:
            encoder = build_encoder(build_name, pretrained=pretrained)
        except Exception as exc:  # hub / download failures
            if cli_name == "dinov2s" and not smoke_test:
                raise LatencyError(
                    "Production DINOv2 benchmark requires facebookresearch/dinov2 "
                    "weights via torch.hub (or pass --encoder-checkpoint). "
                    "Use --smoke-test only for the offline stub; do not treat stub "
                    f"timings as production. Underlying error: {exc}"
                ) from exc
            raise LatencyError(f"Failed to build encoder {build_name}: {exc}") from exc

    if cli_name == "dinov2s" and not smoke_test and _is_offline_dino(encoder):
        raise LatencyError(
            "Production DINOv2 benchmark refused the offline stub. "
            "Install hub weights or pass --encoder-checkpoint with a real backbone."
        )

    encoder = encoder.to(device).eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder, provenance


class FullPipeline(nn.Module):
    """Encoder over 45 tiles + temporal head (smallest T from temporal config).

    ``forward(tiles [B*N, 3, H, W], dt [B, T])`` -> image logits ``[B]``.
    For T>1 the same tile batch is repeated across time (architecture timing only).
    """

    def __init__(self, encoder: nn.Module, head: nn.Module, T: int, d_in: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.T = int(T)
        self.d_in = int(d_in)

    def forward(self, tiles: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """tiles [B*45, 3, 224, 224], dt [B, T] -> image logit [B]."""
        emb = self.encoder(tiles)                          # [B*45, D]
        b = dt.shape[0]
        frame = emb.view(b, N_TILES, self.d_in)            # [B, 45, D]
        if self.T == 1:
            x = frame.unsqueeze(1)                         # [B, 1, 45, D]
        else:
            x = frame.unsqueeze(1).expand(b, self.T, N_TILES, self.d_in).contiguous()
        img_logit, _tile_logit = self.head(x, dt)
        return img_logit


def build_pipeline_for_benchmark(
    *,
    cfg,
    smoke_test: bool,
    encoder_cli: str,
    encoder_checkpoint: Path | None,
    temporal_run: Path | None,
    device: torch.device,
) -> tuple[FullPipeline, dict[str, Any]]:
    """Build encoder + temporal head. Production needs a real temporal run folder."""
    # Fail fast before any weight download when production deps are missing.
    if temporal_run is None and not smoke_test:
        raise LatencyError(
            "Full-pipeline production benchmark requires --temporal-run runs/<id> "
            "(with config.yaml + best.pt). For a non-production architecture check "
            "only, pass --smoke-test."
        )

    encoder, enc_prov = build_encoder_for_benchmark(
        encoder_cli, cfg=cfg, smoke_test=smoke_test,
        checkpoint=encoder_checkpoint, device=device,
    )
    d_in = int(encoder.D)
    provenance: dict[str, Any] = {
        "production": False,
        "smoke_test": smoke_test,
        "encoder": enc_prov,
        "temporal_run": None,
        # Filled from the resolved temporal config (TEMPORAL_KINDS: none|lstm|gru|cfc),
        # not the latency.yaml default stem alone — so a GRU run is never labeled "none".
        "temporal_config": None,
        "note": None,
    }

    if temporal_run is not None:
        run = Path(temporal_run)
        cfg_path = run / "config.yaml"
        ckpt_path = run / "best.pt"
        if not cfg_path.is_file() or not ckpt_path.is_file():
            raise LatencyError(
                f"temporal run {run} needs config.yaml and best.pt for a production "
                "pipeline benchmark."
            )
        tcfg = OmegaConf.load(cfg_path)
        head = build_head(tcfg, d_in)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        head.load_state_dict(state["state_dict"])
        T = int(tcfg.T)
        provenance["temporal_run"] = str(run)
        provenance["production"] = bool(enc_prov.get("production")) and not smoke_test
        provenance["note"] = "encoder + loaded temporal checkpoint"
    else:
        tcfg = OmegaConf.load(configs_dir() / "temporal" / "base.yaml")
        tcfg = OmegaConf.merge(
            tcfg,
            OmegaConf.load(configs_dir() / "temporal" / f"{cfg.temporal_config}.yaml"),
            OmegaConf.create({
                "aggregator": str(cfg.aggregator),
                "d": int(cfg.d),
                "use_dt_feature": bool(cfg.use_dt_feature),
                "cfc_timespans": bool(cfg.cfc_timespans),
                "temporal_input": str(cfg.temporal_input),
                "image_pool": str(cfg.image_pool),
                "topk": int(cfg.topk),
            }),
        )
        head = build_head(tcfg, d_in)
        T = int(tcfg.T)
        provenance["note"] = (
            "smoke-test: randomly initialized temporal head; not a production result"
        )

    # Canonical temporal kind from the head that was actually built (e.g. gru, not "none").
    provenance["temporal_config"] = str(tcfg.temporal)

    pipe = FullPipeline(encoder, head.to(device).eval(), T=T, d_in=d_in).to(device).eval()
    for p in pipe.parameters():
        p.requires_grad_(False)
    return pipe, provenance


def machine_info(label: str | None, device: torch.device) -> dict[str, Any]:
    """Hostname / platform / torch / CUDA metadata for the JSON report."""
    host = socket.gethostname()
    cuda_name = None
    if device.type == "cuda":
        cuda_name = torch.cuda.get_device_name(device)
    return {
        "label": label or host,
        "hostname": host,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": cuda_name,
    }


def sanitize_machine_label(label: str) -> str:
    """Filename-safe machine label."""
    out = []
    for ch in label.strip():
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "machine"


def resolve_output_path(
    runs_root: Path,
    machine: str,
    day: str,
    *,
    overwrite: bool = False,
) -> Path:
    """``runs/latency_{machine}_{yyyymmdd}.json``; collision-safe unless overwrite."""
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    safe = sanitize_machine_label(machine)
    base = runs_root / f"latency_{safe}_{day}.json"
    if overwrite or not base.exists():
        return base
    for i in range(1, 10_000):
        cand = runs_root / f"latency_{safe}_{day}_{i}.json"
        if not cand.exists():
            return cand
    raise LatencyError(f"Could not find a free latency filename under {runs_root}")


def validate_latency_report(report: dict[str, Any]) -> None:
    """Raise ``ValueError`` if the latency JSON is missing required keys/types."""
    for key in ("schema_version", "project", "commit", "timestamp_utc", "machine",
                "methodology", "benchmarks"):
        if key not in report:
            raise ValueError(f"latency report missing {key!r}")
    if int(report["schema_version"]) != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {report['schema_version']}")
    if report["project"] != "smokesentry":
        raise ValueError("project must be 'smokesentry'")
    if not isinstance(report["benchmarks"], list) or not report["benchmarks"]:
        raise ValueError("benchmarks must be a non-empty list")
    for i, row in enumerate(report["benchmarks"]):
        for key in (
            "name", "kind", "architecture", "device", "dtype", "batch_size", "tiles",
            "input_shape", "warmup_iterations", "timed_iterations",
            "mean_ms", "std_ms", "min_ms", "max_ms", "throughput_fps", "provenance",
        ):
            if key not in row:
                raise ValueError(f"benchmark[{i}] missing {key!r}")
        if row["tiles"] != N_TILES:
            raise ValueError(f"benchmark[{i}] tiles must be {N_TILES}")
        prov = row["provenance"]
        if "production" not in prov:
            raise ValueError(f"benchmark[{i}].provenance.production required")


def _throughput(mean_ms: float, batch_size: int) -> float | None:
    if mean_ms <= 0:
        return None
    return float(batch_size) * 1000.0 / mean_ms


def iteration_counts(cfg, smoke_test: bool) -> tuple[int, int]:
    """Warm-up / timed counts from yaml (smoke_test block when ``smoke_test``)."""
    if smoke_test:
        return (
            int(cfg.smoke_test.warmup_iterations),
            int(cfg.smoke_test.timed_iterations),
        )
    return int(cfg.warmup_iterations), int(cfg.timed_iterations)


def run_encoder_benchmark(
    cli_name: str,
    *,
    device: torch.device,
    cfg,
    smoke_test: bool,
    checkpoint: Path | None,
) -> dict[str, Any]:
    """Time encoder forward on ``batch_size`` frames × ``N_TILES`` tiles."""
    warmup, timed = iteration_counts(cfg, smoke_test)
    batch_size = int(cfg.batch_size)
    dtype = _dtype_from_name(str(cfg.dtype))

    # Construction / load excluded from timing.
    encoder, provenance = build_encoder_for_benchmark(
        cli_name, cfg=cfg, smoke_test=smoke_test, checkpoint=checkpoint, device=device,
    )
    tiles = make_tile_batch(batch_size, device, dtype)

    def _fwd() -> torch.Tensor:
        return encoder(tiles)

    stats = measure_forward(_fwd, device=device, warmup=warmup, timed=timed)
    arch = {
        "mnv3l": "MobileNetV3-Large",
        "dinov2s": "DINOv2 ViT-S/14",
    }[cli_name]
    return {
        "name": f"{cli_name}_encoder",
        "kind": "encoder",
        "architecture": arch,
        "device": device.type,
        "dtype": str(cfg.dtype),
        "batch_size": batch_size,
        "tiles": N_TILES,
        "input_shape": list(tiles.shape),
        "warmup_iterations": warmup,
        "timed_iterations": timed,
        **stats,
        "throughput_fps": _throughput(stats["mean_ms"], batch_size),
        "provenance": provenance,
    }


def run_pipeline_benchmark(
    *,
    device: torch.device,
    cfg,
    smoke_test: bool,
    encoder_cli: str,
    encoder_checkpoint: Path | None,
    temporal_run: Path | None,
) -> dict[str, Any]:
    """Time encoder + cross-tile temporal head for ``batch_size`` frames."""
    warmup, timed = iteration_counts(cfg, smoke_test)
    batch_size = int(cfg.batch_size)
    dtype = _dtype_from_name(str(cfg.dtype))

    pipe, provenance = build_pipeline_for_benchmark(
        cfg=cfg, smoke_test=smoke_test, encoder_cli=encoder_cli,
        encoder_checkpoint=encoder_checkpoint, temporal_run=temporal_run, device=device,
    )
    tiles = make_tile_batch(batch_size, device, dtype)
    dt = torch.full((batch_size, pipe.T), 1.0, device=device, dtype=dtype)

    def _fwd() -> torch.Tensor:
        return pipe(tiles, dt)

    stats = measure_forward(_fwd, device=device, warmup=warmup, timed=timed)
    return {
        "name": "full_pipeline",
        "kind": "pipeline",
        "architecture": (
            f"encoder={encoder_cli}+temporal={provenance.get('temporal_config')}"
            f"+T={pipe.T}+aggregator={cfg.aggregator}"
        ),
        "device": device.type,
        "dtype": str(cfg.dtype),
        "batch_size": batch_size,
        "tiles": N_TILES,
        "input_shape": {"tiles": list(tiles.shape), "dt": list(dt.shape)},
        "temporal_T": pipe.T,
        "warmup_iterations": warmup,
        "timed_iterations": timed,
        **stats,
        "throughput_fps": _throughput(stats["mean_ms"], batch_size),
        "provenance": provenance,
    }


def build_report(
    benchmarks: list[dict[str, Any]],
    *,
    machine: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Assemble the top-level latency JSON document."""
    return {
        "schema_version": SCHEMA_VERSION,
        "project": "smokesentry",
        "commit": get_git_commit(short=False),
        "timestamp_utc": now_utc_iso(),
        "seed": int(seed),
        "machine": machine,
        "methodology": {
            "included": INCLUDED,
            "excluded": EXCLUDED,
            "tiles_per_frame": N_TILES,
            "tile_px": TILE,
        },
        "benchmarks": benchmarks,
    }


def write_report(report: dict[str, Any], path: Path) -> Path:
    """Validate then write JSON (parents created)."""
    validate_latency_report(report)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI for encoder-only and full-pipeline latency benchmarks."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--encoder", choices=ENCODER_CLI_CHOICES,
        help="encoder-only: mnv3l (MobileNetV3-Large) or dinov2s (ViT-S/14)",
    )
    mode.add_argument(
        "--pipeline", action="store_true",
        help="full path: encode 45 tiles + temporal head (needs --temporal-run "
             "unless --smoke-test)",
    )
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--warmup", type=int, default=None,
                    help="override configs/encoder/latency.yaml warmup_iterations")
    ap.add_argument("--timed", type=int, default=None,
                    help="override configs/encoder/latency.yaml timed_iterations")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--machine", type=str, default=None,
                    help="label embedded in the output filename (default: hostname)")
    ap.add_argument("--output", type=Path, default=None,
                    help="explicit JSON path (default: runs/latency_{machine}_{date}.json)")
    ap.add_argument("--runs-root", type=Path, default=None)
    ap.add_argument("--overwrite", action="store_true",
                    help="allow replacing an existing default output file")
    ap.add_argument("--smoke-test", action="store_true",
                    help="tiny iteration counts; offline/random weights; "
                         "provenance.production=false")
    ap.add_argument("--encoder-checkpoint", type=Path, default=None,
                    help="optional TileClassifier best.pt (skips hub/ImageNet download)")
    ap.add_argument("--temporal-run", type=Path, default=None,
                    help="runs/<temporal_id> with config.yaml + best.pt (pipeline)")
    ap.add_argument("--pipeline-encoder", choices=ENCODER_CLI_CHOICES, default="mnv3l",
                    help="encoder used inside --pipeline (default mnv3l)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """Run the selected benchmark and write the latency JSON; return its path."""
    args = parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.smoke_test:
        smoke_ov: dict[str, Any] = {}
        if args.warmup is not None:
            smoke_ov["warmup_iterations"] = args.warmup
        if args.timed is not None:
            smoke_ov["timed_iterations"] = args.timed
        if smoke_ov:
            overrides["smoke_test"] = smoke_ov
    else:
        if args.warmup is not None:
            overrides["warmup_iterations"] = args.warmup
        if args.timed is not None:
            overrides["timed_iterations"] = args.timed
    cfg = load_latency_config(overrides)
    seed = int(cfg.seed)
    seed_everything(seed)
    device = resolve_device(args.device)

    if args.pipeline:
        row = run_pipeline_benchmark(
            device=device, cfg=cfg, smoke_test=args.smoke_test,
            encoder_cli=args.pipeline_encoder,
            encoder_checkpoint=args.encoder_checkpoint,
            temporal_run=args.temporal_run,
        )
    else:
        row = run_encoder_benchmark(
            args.encoder, device=device, cfg=cfg, smoke_test=args.smoke_test,
            checkpoint=args.encoder_checkpoint,
        )

    machine = machine_info(args.machine, device)
    report = build_report([row], machine=machine, seed=seed)
    root = Path(args.runs_root) if args.runs_root is not None else runs_dir()
    if args.output is not None:
        out = Path(args.output)
        if out.exists() and not args.overwrite:
            raise LatencyError(
                f"output exists: {out} (pass --overwrite or choose another --output)"
            )
    else:
        out = resolve_output_path(
            root, machine["label"], today_yyyymmdd(), overwrite=args.overwrite,
        )
    write_report(report, out)
    prod = row["provenance"].get("production")
    print(
        f"wrote {out}: {row['name']} mean={row['mean_ms']:.3f} ms "
        f"({row['device']}, production={prod})"
    )
    return out


if __name__ == "__main__":
    try:
        main()
    except LatencyError as err:
        print(f"latency error: {err}", file=sys.stderr)
        raise SystemExit(2) from err
