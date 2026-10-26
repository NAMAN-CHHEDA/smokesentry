"""False-alarm metrics (design doc section 10.1), reusing the shared alarm rule."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from smokesentry.eval.ttd import camera_hours
from smokesentry.temporal.alarm import false_alarm_events


def fa_events(df: pd.DataFrame, theta: float, k: int) -> int:
    """Alarm runs that start before ignition, summed over fires. df: C5 rows of one split."""
    total = 0
    for _, g in df.sort_values("offset_s").groupby("fire_id"):
        total += false_alarm_events(g["p_smoke"].to_numpy(), g["offset_s"].to_numpy(), theta, k)
    return total


def fa_per_camera_hour(df: pd.DataFrame, theta: float, k: int) -> tuple[int, float, float | None]:
    """(events, camera_hours, events per camera-hour or None if there is no pre-ignition time)."""
    events, hours = fa_events(df, theta, k), camera_hours(df)
    return events, hours, (events / hours if hours > 0 else None)


def load_cloud_tags(path: str | Path) -> set[str] | None:
    """Cloudy fire ids from cloud_tags_v1.csv (fire_id, cloudy in {y, n, 1, 0}); None if absent."""
    path = Path(path)
    if not path.is_file():
        return None
    tags = pd.read_csv(path, dtype=str)
    cloudy = tags["cloudy"].str.strip().str.lower().isin({"y", "yes", "1", "true"})
    return set(tags.loc[cloudy, "fire_id"])


def cloud_fa_rate(df: pd.DataFrame, threshold: float, cloudy: set[str] | None) -> float | None:
    """False positive rate on pre-ignition frames of cloudy fires; None without tags/frames."""
    if not cloudy:
        return None
    neg = df[(df["offset_s"] < 0) & df["fire_id"].isin(cloudy)]
    if neg.empty:
        return None
    return float((neg["p_smoke"] >= threshold).mean())
