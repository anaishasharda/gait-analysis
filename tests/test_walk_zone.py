from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from gaitscreen.calibration.floor import FloorSetup
from gaitscreen.flagging.engine import evaluate
from gaitscreen.pose.schema import SIDE_LANDMARKS
from gaitscreen.types import GaitCycle, GaitEvent, PixelSeries, QualityReport, SessionMetrics, VideoInfo
from gaitscreen.walk_zone import apply_walk_zone, measurement_hash

W, H = 1280, 720


def _floor(length=4.0):
    return FloorSetup(
        points=[[0.1, 0.8], [0.9, 0.8], [0.9, 0.6], [0.1, 0.6]],
        length_m=length, depth_m=1.0, width=W, height=H,
        diagonal_m=float(np.hypot(length, 1.0)), validated_at="2026-12-12T00:00:00+00:00")


def _series_and_events(footfalls, *, ankle_only=False):
    """Footfalls are (side, floor_x_m, floor_y_m), one heel strike each."""
    n = 300
    xy = np.full((n, 33, 2), np.nan)
    visibility = np.ones((n, 33))
    valid = np.ones((n, 33), dtype=bool)
    events = []
    for i, (side, x_m, y_m) in enumerate(footfalls):
        frame = 20 + i * 30
        t = frame / 60.0
        image_x = 128 + 256 * x_m
        image_y = 576 - 144 * y_m
        point = np.array([image_x, H - image_y])
        for name in ("heel", "foot_index", "ankle"):
            idx = int(SIDE_LANDMARKS[side][name])
            xy[frame:frame + 10, idx] = point
            if ankle_only and name != "ankle":
                visibility[frame:frame + 10, idx] = 0.0
                valid[frame:frame + 10, idx] = False
        events.append(GaitEvent(t=t, kind="heel_strike", side=side, frame=frame))
        events.append(GaitEvent(t=(frame + 10) / 60.0, kind="toe_off",
                                side=side, frame=frame + 10))
    series = PixelSeries(
        t=np.arange(n) / 60.0, xy=xy, visibility=visibility, valid=valid,
        video=VideoInfo(path=Path("synthetic.mkv"), width=W, height=H, fps=60, n_frames=n))
    return series, events


def _cycles(count):
    cycles = []
    for i in range(count):
        start = 20 + i * 60
        cycles.append(GaitCycle(
            side="left", t_start=start / 60.0, t_end=(start + 60) / 60.0,
            start_frame=start, end_frame=start + 60, pass_index=0,
            contra_heel_strike_t=(start + 30) / 60.0))
    return cycles


def _extraction(floor):
    return SimpleNamespace(
        floor_setup=floor,
        calibration=floor.calibration_for(W, H),
        lens=None,
        camera_view={"backend": "opencv", "sensor_mode": "auto", "rotate": 0,
                     "width": W, "height": H})


def _footfalls(cycles, y=0.5):
    out = []
    for i in range(2 * len(cycles) + 1):
        out.append(("left" if i % 2 == 0 else "right", 1.0 + 0.25 * i, y))
    return out


def test_stride_crossing_near_edge_is_excluded(cfg):
    cycles = _cycles(1)
    series, events = _series_and_events(_footfalls(cycles, y=-0.1))
    report = apply_walk_zone(series, events, cycles, _extraction(_floor()), cfg)
    assert cycles[0].valid is False
    assert report["excluded_reasons"] == {"crossed the near edge": 1}


def test_all_footfalls_inside_are_included(cfg):
    cycles = _cycles(4)
    series, events = _series_and_events(_footfalls(cycles))
    report = apply_walk_zone(series, events, cycles, _extraction(_floor()), cfg)
    assert report["included_strides"] == 4
    assert all(c.valid for c in cycles)
    assert report["withheld"] is False


def test_two_included_strides_report_but_do_not_move_baseline(cfg):
    cycles = _cycles(2)
    series, events = _series_and_events(_footfalls(cycles))
    report = apply_walk_zone(series, events, cycles, _extraction(_floor()), cfg)
    assert report["included_strides"] == 2
    assert report["withheld"] is False
    assert report["min_strides"] == 2
    assert report["baseline_min_strides"] == 4


def test_stride_thresholds_are_configurable(cfg):
    cfg = cfg.with_overrides({"features": {
        "min_cycles_for_measurement": 3,
        "min_cycles_for_session": 5,
    }})
    cycles = _cycles(2)
    series, events = _series_and_events(_footfalls(cycles))
    report = apply_walk_zone(series, events, cycles, _extraction(_floor()), cfg)
    assert report["withheld"] is True
    assert report["min_strides"] == 3
    assert report["baseline_min_strides"] == 5


def test_one_included_stride_withholds(cfg):
    cycles = _cycles(1)
    series, events = _series_and_events(_footfalls(cycles))
    report = apply_walk_zone(series, events, cycles, _extraction(_floor()), cfg)
    assert report["included_strides"] == 1
    assert report["withheld"] is True


def test_ankle_fallback_over_half_is_low_confidence(cfg):
    cycles = _cycles(4)
    series, events = _series_and_events(_footfalls(cycles), ankle_only=True)
    report = apply_walk_zone(series, events, cycles, _extraction(_floor()), cfg)
    assert report["ankle_fallback_strides"] == 4
    assert report["low_confidence"] is True


def test_hash_change_starts_new_baseline_period(cfg):
    floor = _floor()
    first = measurement_hash(floor, boundary_rule="strict")
    changed = measurement_hash(_floor(length=4.1), boundary_rule="strict")
    assert first != changed
    history = pd.DataFrame({
        "session_date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
        "gait_speed_mps": [1.0, 1.0, 1.0],
        "measurement_hash": [first, first, first],
        "low_confidence": [0, 0, 0],
    })
    result = evaluate(
        SessionMetrics(gait_speed_mps=0.7),
        QualityReport(score=1.0, low_confidence=False),
        history, cfg, measurement_hash=changed)
    assert result.baselines["gait_speed_mps"].available is False


def test_hip_midpoint_fallback_with_realistic_hip_height(cfg):
    floor = _floor(length=1.5)
    cycles = _cycles(4)
    series, events = _series_and_events(_footfalls(cycles))
    # Hips about a metre above floor: image y 250, well above taped band.
    for idx in (23, 24):
        series.xy[:, idx] = np.array([640.0, H - 250.0])
    # Ankles near floor inside rectangle along-walk span.
    for side in ("left", "right"):
        idx = int(SIDE_LANDMARKS[side]["ankle"])
        series.xy[:, idx] = np.array([500.0, H - 520.0])
    report = apply_walk_zone(series, events, cycles, _extraction(floor), cfg)
    assert report["boundary_rule"] == "hip_midpoint"
    assert report["included_strides"] == 4


def test_hash_includes_depth_margin_and_short_rectangle(cfg):
    floor = _floor()
    base = measurement_hash(floor, boundary_rule="strict",
                            walk_zone_config={"depth_margin_m": 0.0,
                                              "short_rectangle_m": 2.0})
    assert base != measurement_hash(
        floor, boundary_rule="strict",
        walk_zone_config={"depth_margin_m": 0.1, "short_rectangle_m": 2.0})
    assert base != measurement_hash(
        floor, boundary_rule="strict",
        walk_zone_config={"depth_margin_m": 0.0, "short_rectangle_m": 1.8})
