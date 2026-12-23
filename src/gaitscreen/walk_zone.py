"""Walk-zone measurement rules.

The floor rectangle is the trusted measurement area.  The trigger may record
extensions at either end, but a stride is measured only when all three
footfalls that define it land inside the rectangle.  This module owns that
rule, the audit report, and the measurement hash used to keep baselines from
mixing unlike setups.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Optional

import numpy as np

from .config import Config
from .pose.schema import HIPS, SIDE_LANDMARKS
from .types import GaitCycle, GaitEvent, PixelSeries
from .version import ALGO_VERSION


def effective_boundary_rule(floor, cfg: Config) -> str:
    rule = str(getattr(floor, "boundary_rule", None) or cfg.get(
        "walk_zone.boundary_rule", "auto"))
    if rule == "auto":
        short = float(cfg.get("walk_zone.short_rectangle_m", 2.0))
        return "hip_midpoint" if float(floor.length_m) < short else "strict"
    if rule not in ("strict", "hip_midpoint"):
        raise ValueError(f"unknown walk-zone boundary rule {rule!r}")
    return rule


def measurement_hash(floor, *, lens=None, camera_view: Optional[dict] = None,
                     boundary_rule: str = "strict",
                     walk_zone_config: Optional[dict] = None) -> str:
    """Hash every setup choice that can change the measurement."""
    lens_data = None
    if lens is not None:
        lens_data = lens.to_dict() if hasattr(lens, "to_dict") else str(lens)
    payload = {
        "rectangle": {
            "points": [[round(float(x), 6) for x in p] for p in floor.points],
            "length_m": float(floor.length_m),
            "depth_m": float(floor.depth_m),
            "width": int(floor.width),
            "height": int(floor.height),
        },
        "lens": lens_data,
        "camera_view": camera_view or {},
        "boundary_rule": boundary_rule,
        "walk_zone": {
            "depth_margin_m": float((walk_zone_config or {}).get("depth_margin_m", 0.0)),
            "short_rectangle_m": float((walk_zone_config or {}).get("short_rectangle_m", 2.0)),
        },
        "algorithm_version": ALGO_VERSION,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                     default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def apply_walk_zone(series: PixelSeries, events: list[GaitEvent],
                    cycles: list[GaitCycle], extraction, cfg: Config) -> dict:
    """Filter cycles to the floor rectangle and return an audit report.

    Cycles already invalid for another reason keep that reason.  Valid cycles
    that cross the rectangle are invalidated with a walk-zone reason.  The
    returned report contains counts and reasons only, never footfall
    positions.
    """
    floor = getattr(extraction, "floor_setup", None)
    calibration = getattr(extraction, "calibration", None)
    if floor is None or calibration is None or getattr(
            calibration, "method", None) != "homography":
        return {"enabled": False}
    if not bool(cfg.get("walk_zone.enabled", True)):
        return {"enabled": False}

    rule = effective_boundary_rule(floor, cfg)
    depth_margin = float(cfg.get("walk_zone.depth_margin_m", 0.0))
    excluded: Counter[str] = Counter()
    included = 0
    ankle_fallback_included = 0
    included_frames = np.zeros(series.n_frames, dtype=bool)

    for cycle in cycles:
        if not cycle.valid:
            continue
        if rule == "hip_midpoint":
            inside, reason = _hip_midpoint_inside(series, cycle, floor, calibration)
            cycle.ankle_fallback = False
            cycle.footfall_floor_m = []
        else:
            footfalls, fallback, missing = _cycle_footfalls(
                series, events, cycle, calibration, cfg)
            cycle.footfall_floor_m = footfalls
            cycle.ankle_fallback = fallback
            if missing:
                inside, reason = False, missing
            else:
                inside, reason = _footfalls_inside(
                    footfalls, floor, depth_margin)
        if inside:
            included += 1
            ankle_fallback_included += int(cycle.ankle_fallback)
            start = max(0, cycle.start_frame)
            stop = min(series.n_frames, cycle.end_frame + 1)
            included_frames[start:stop] = True
        else:
            cycle.valid = False
            cycle.walk_zone_reason = reason
            cycle.exclusion_reason = reason
            excluded[reason] += 1

    min_strides = max(1, int(cfg.get("features.min_cycles_for_measurement", 2)))
    baseline_min_strides = max(
        min_strides, int(cfg.get("features.min_cycles_for_session", 4)))
    withheld = included < min_strides
    fallback_frac = (ankle_fallback_included / included) if included else 0.0
    camera_view = dict(getattr(extraction, "camera_view", None) or {})
    camera_view.setdefault("width", int(series.video.width))
    camera_view.setdefault("height", int(series.video.height))
    report = {
        "enabled": True,
        "boundary_rule": rule,
        "measurement_hash": measurement_hash(
            floor, lens=getattr(extraction, "lens", None),
            camera_view=camera_view, boundary_rule=rule,
            walk_zone_config={
                "depth_margin_m": depth_margin,
                "short_rectangle_m": float(cfg.get("walk_zone.short_rectangle_m", 2.0)),
            }),
        "rectangle_m": [float(floor.length_m), float(floor.depth_m)],
        "included_strides": included,
        "excluded_strides": int(sum(excluded.values())),
        "excluded_reasons": dict(sorted(excluded.items())),
        "ankle_fallback_strides": ankle_fallback_included,
        "ankle_fallback_frac": round(float(fallback_frac), 4),
        "low_confidence": bool(included and fallback_frac > 0.5),
        "withheld": bool(withheld),
        "min_strides": min_strides,
        "baseline_min_strides": baseline_min_strides,
        "validated": bool(getattr(floor, "validated_at", None)),
    }
    if excluded:
        report["summary"] = (
            f"{sum(excluded.values())} excluded: " + ", ".join(
                f"{count} {reason}" for reason, count in sorted(excluded.items())))
    # Transient, for identity/landmark retention.  Callers must not serialise
    # this mask or the footfall positions into result.json.
    report["_included_frame_mask"] = included_frames
    return report


def public_report(report: dict) -> dict:
    return {k: v for k, v in (report or {}).items() if not k.startswith("_")}


def _footfalls_inside(footfalls, floor, depth_margin: float):
    if len(footfalls) != 3:
        return False, "missing contralateral footfall"
    for x, y in footfalls:
        if y < -depth_margin:
            return False, "crossed the near edge"
        if y > float(floor.depth_m) + depth_margin:
            return False, "crossed the far edge"
        if x < 0:
            return False, "crossed the entry edge"
        if x > float(floor.length_m):
            return False, "crossed the exit edge"
    return True, None


def _cycle_footfalls(series, events, cycle, calibration, cfg):
    other = "right" if cycle.side == "left" else "left"
    wanted = [(cycle.side, cycle.t_start), (other, cycle.contra_heel_strike_t),
              (cycle.side, cycle.t_end)]
    if wanted[1][1] is None:
        return [], False, "missing contralateral footfall"
    footfalls = []
    fallback = False
    for side, t in wanted:
        event = _event_at(events, side, float(t))
        if event is None:
            return [], False, "missing contralateral footfall"
        point, used_fallback = _footfall_floor(series, events, event,
                                               calibration, cfg)
        if point is None:
            return [], used_fallback, "footfall position unavailable"
        footfalls.append(point)
        fallback = fallback or used_fallback
    return footfalls, fallback, None


def _event_at(events, side: str, t: float) -> Optional[GaitEvent]:
    candidates = [e for e in events if e.kind == "heel_strike"
                  and e.side == side and abs(e.t - t) < 1e-6]
    return candidates[0] if candidates else None


def _footfall_floor(series, events, event, calibration, cfg):
    """Planted-foot floor position for one heel strike.

    Median heel and toe positions during stance, averaged.  When heel/toe
    visibility is poor, fall back to the ankle and say so.
    """
    toe_off = [e for e in events if e.kind == "toe_off" and e.side == event.side
               and e.t > event.t]
    end_frame = min(toe_off, key=lambda e: e.t).frame if toe_off else event.frame
    start = max(0, event.frame)
    stop = min(series.n_frames, max(start + 1, end_frame + 1))
    frames = slice(start, stop)
    min_vis = float(cfg.get("landmarks.visibility_threshold", 0.5))
    heel_i = int(SIDE_LANDMARKS[event.side]["heel"])
    toe_i = int(SIDE_LANDMARKS[event.side]["foot_index"])
    ankle_i = int(SIDE_LANDMARKS[event.side]["ankle"])

    def median_point(index: int):
        ok = (series.valid[frames, index]
              & (series.visibility[frames, index] >= min_vis))
        points = series.xy[frames, index][ok]
        points = points[np.isfinite(points).all(axis=1)]
        return np.median(points, axis=0) if len(points) else None

    heel = median_point(heel_i)
    toe = median_point(toe_i)
    fallback = False
    if heel is not None and toe is not None:
        pixel_y_up = 0.5 * (heel + toe)
    else:
        pixel_y_up = median_point(ankle_i)
        fallback = True
        if pixel_y_up is None:
            return None, fallback
    image_point = np.array([[pixel_y_up[0],
                             series.video.height - pixel_y_up[1]]], dtype=float)
    floor_point = calibration.image_to_floor(image_point)[0]
    if not np.isfinite(floor_point).all():
        return None, fallback
    return (float(floor_point[0]), float(floor_point[1])), fallback


def _hip_midpoint_inside(series, cycle, floor, calibration):
    """Short-rectangle fallback: along-walk position only.

    Hips are about a metre above the floor, so testing the hip image point
    against the taped floor rectangle excludes everyone.  Use ankle midpoint
    projected to the floor and check only its along-walk coordinate; if ankles
    are unavailable, use hip x against the rectangle left/right image edges.
    """
    frame = int(np.clip((cycle.start_frame + cycle.end_frame) // 2,
                        0, series.n_frames - 1))
    ankle = series.midpoint(
        int(SIDE_LANDMARKS["left"]["ankle"]),
        int(SIDE_LANDMARKS["right"]["ankle"]))[frame]
    if np.isfinite(ankle).all():
        image_point = np.array([[ankle[0], series.video.height - ankle[1]]], dtype=float)
        floor_point = calibration.image_to_floor(image_point)[0]
        if np.isfinite(floor_point).all():
            inside = 0.0 <= float(floor_point[0]) <= float(floor.length_m)
            return inside, None if inside else "along-walk position outside the rectangle"
    hip = series.midpoint(*HIPS)[frame]
    if not np.isfinite(hip).all():
        return False, "hip midpoint unavailable"
    xs = [float(p[0]) for p in floor.points]
    x_frac = float(hip[0] / series.video.width)
    inside = min(xs) <= x_frac <= max(xs)
    return inside, None if inside else "along-walk position outside the rectangle"
