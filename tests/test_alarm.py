import numpy as np

from smokesentry.temporal.alarm import alarm_mask, false_alarm_events, first_alarm_offset


def test_alarm_mask_needs_k_consecutive():
    p = np.array([0.9, 0.2, 0.7, 0.8, 0.9, 0.1])
    assert alarm_mask(p, 0.6, 1).tolist() == [True, False, True, True, True, False]
    assert alarm_mask(p, 0.6, 2).tolist() == [False, False, False, True, True, False]
    assert alarm_mask(p, 0.6, 3).tolist() == [False, False, False, False, True, False]


def test_first_alarm_offset_only_after_ignition():
    p = np.array([0.9, 0.9, 0.1, 0.1, 0.9, 0.9])
    off = np.array([-120, -60, 0, 60, 120, 180])
    assert first_alarm_offset(p, off, 0.5, 2) == 180
    assert first_alarm_offset(p, off, 0.5, 1) == 120
    assert first_alarm_offset(np.zeros(6), off, 0.5, 1) is None


def test_false_alarm_events_counts_runs():
    p = np.array([0.9, 0.9, 0.1, 0.9, 0.9, 0.9])
    off = np.array([-300, -240, -180, -120, -60, 0])
    assert false_alarm_events(p, off, 0.5, 1) == 2
    assert false_alarm_events(p, off, 0.5, 3) == 0  # second run reaches 3 only at offset 0
