"""Alarm rule shared by temporal, eval and app (design doc section 8.3).

An alarm fires at the first frame where p_smoke >= theta for k consecutive available frames.
All arrays are one fire's frames in time order.
"""

from __future__ import annotations

import numpy as np


def alarm_mask(p: np.ndarray, theta: float, k: int) -> np.ndarray:
    """True at frame t if p[t-k+1..t] are all >= theta (frames in time order). [N] -> [N] bool."""
    hit = (np.asarray(p) >= theta).astype(int)
    run = np.zeros_like(hit)
    for t in range(len(hit)):
        run[t] = run[t - 1] + 1 if hit[t] and t > 0 else hit[t]
    return run >= k


def first_alarm_offset(p: np.ndarray, offsets: np.ndarray, theta: float, k: int) -> int | None:
    """Offset (s) of the first alarm at or after ignition (offset >= 0); None if never."""
    offsets = np.asarray(offsets)
    m = alarm_mask(p, theta, k) & (offsets >= 0)
    return int(offsets[m.argmax()]) if m.any() else None


def false_alarm_events(p: np.ndarray, offsets: np.ndarray, theta: float, k: int) -> int:
    """Number of separate alarm runs that start before ignition."""
    offsets = np.asarray(offsets)
    m = alarm_mask(p, theta, k) & (offsets < 0)
    starts = m & ~np.concatenate([[False], m[:-1]])
    return int(starts.sum())
