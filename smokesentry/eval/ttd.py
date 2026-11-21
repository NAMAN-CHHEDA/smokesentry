"""Time-to-detection metrics (design doc section 10.1). Inputs are C5 rows of one split."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from smokesentry.temporal.alarm import first_alarm_offset


def ttd_smokeynet(df: pd.DataFrame, threshold: float) -> tuple[float, int]:
    """df: C5 rows for one split. Returns (mean TTD in minutes over detected fires, n missed)."""
    ttds, missed = [], 0
    for _, g in df.sort_values("offset_s").groupby("fire_id"):
        pos = g[g["label"] == 1]
        if pos.empty:
            continue
        first_pos = pos["offset_s"].iloc[0]
        hit = pos[pos["p_smoke"] >= threshold]
        if hit.empty:
            missed += 1
            continue
        ttds.append((hit["offset_s"].iloc[0] - first_pos) / 60.0)
    return (float(np.mean(ttds)) if ttds else float("nan")), missed


def camera_hours(df: pd.DataFrame) -> float:
    """Total pre-ignition time across fires, in hours."""
    hours = 0.0
    for _, g in df.groupby("fire_id"):
        neg = g[g["offset_s"] < 0]["offset_s"]
        if len(neg):
            hours += (0 - neg.min()) / 3600.0
    return hours


def alarm_ttd_per_fire(df: pd.DataFrame, theta: float, k: int) -> pd.DataFrame:
    """One row per fire with positives: first_pos_s, alarm_s (None if missed), ttd_min,
    horizon_min (last positive minus first positive offset, in minutes)."""
    rows = []
    for fire_id, g in df.sort_values("offset_s").groupby("fire_id"):
        pos = g[g["label"] == 1]
        if pos.empty:
            continue
        first_pos = int(pos["offset_s"].iloc[0])
        alarm = first_alarm_offset(g["p_smoke"].to_numpy(), g["offset_s"].to_numpy(), theta, k)
        rows.append({
            "fire_id": fire_id, "first_pos_s": first_pos, "alarm_s": alarm,
            "ttd_min": None if alarm is None else (alarm - first_pos) / 60.0,
            "horizon_min": (int(pos["offset_s"].iloc[-1]) - first_pos) / 60.0,
        })
    return pd.DataFrame(rows, columns=["fire_id", "first_pos_s", "alarm_s", "ttd_min",
                                       "horizon_min"])


def alarm_ttd_summary(df: pd.DataFrame, theta: float, k: int,
                      rate_minutes: Sequence[float] = (2, 5)) -> dict[str, float | int | None]:
    """Alarm TTD mean/median (detected fires), penalized TTD (missed fire = its horizon) and
    detection rates within each of ``rate_minutes`` (share of all fires with positives)."""
    per = alarm_ttd_per_fire(df, theta, k)
    detected = per["ttd_min"].notna()
    ttd = per.loc[detected, "ttd_min"].astype(float)
    pttd = np.where(detected, per["ttd_min"].astype(float).fillna(0.0), per["horizon_min"])
    out: dict[str, float | int | None] = {
        "ttd_mean_min": float(ttd.mean()) if len(ttd) else None,
        "ttd_median_min": float(ttd.median()) if len(ttd) else None,
        "pttd_min": float(np.mean(pttd)) if len(per) else None,
        "n_fires_missed_alarm": int((~detected).sum()),
        "n_fires_detected": int(detected.sum()),
    }
    for m in rate_minutes:
        rate = float(((ttd <= m).sum()) / len(per)) if len(per) else None
        out[f"detect_rate_{m:g}min"] = rate
    return out
