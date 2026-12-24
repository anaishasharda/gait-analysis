"""Session-level feature extraction: segmentation through to the metric set.

The guiding rule throughout is that a metric which cannot be measured is reported
as missing, with a reason, and never defaulted. In a screening tool a plausible
default reads as a normal result, and a normal result is precisely what a missed
decline looks like.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import Config
from ..quality import view as view_module
from ..quality.view import ViewClassification
from ..segmentation import cycles as cycles_module
from ..segmentation import direction as direction_module
from ..segmentation.events import (EventSet, detect_events,
                                   independent_cadence_spm)
from ..identity.signature import BODY_TRAITS, walk_signature
from ..types import (CORE_METRICS, AngleCurves, GaitCycle, GaitEvent,
                     SessionMetrics, WalkPass)
from ..walk_zone import apply_walk_zone
from . import angles as angles_module
from . import asymmetry as asymmetry_module
from . import coronal as coronal_module
from . import spatiotemporal, trunk as trunk_module
from . import variability as variability_module


@dataclass
class SessionAnalysis:
    """Everything the feature stage produces, including its own diagnostics."""

    metrics: SessionMetrics
    angles: AngleCurves
    passes: list[WalkPass] = field(default_factory=list)
    events: list[GaitEvent] = field(default_factory=list)
    cycles: list[GaitCycle] = field(default_factory=list)
    cycle_summary: dict = field(default_factory=dict)
    range_of_motion: dict[str, float] = field(default_factory=dict)
    direction_method: str = ""
    camera_side: str | None = None
    view: "ViewClassification | None" = None
    event_agreement_ms: float | None = None
    walk_zone: dict = field(default_factory=dict)
    selected_segment: tuple[int, int] | None = None
    selected_segments: list[tuple[int, int]] = field(default_factory=list)
    discarded_segments: int = 0
    interrupted: bool = False
    interruption_gap_s: float = 0.0
    discarded_pass_fragments: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def valid_cycles(self) -> list[GaitCycle]:
        return [c for c in self.cycles if c.valid]


def _analyse_coronal(extraction, cfg: Config, view: ViewClassification,
                     notes: list[str]) -> SessionAnalysis:
    """Measure a towards-camera recording, and refuse what it cannot support.

    Kept as its own path rather than as a branch inside the sagittal one. The
    two share almost nothing: there is no anterior axis to segment on, no heel
    strike, and no gait cycle in the sense the rest of the pipeline means. What
    they do share is the contract that an unavailable metric is reported as
    unavailable, with a reason, and never filled in.
    """
    metrics = SessionMetrics()
    result = coronal_module.analyse_coronal(extraction.series, cfg)

    for metric, reason in coronal_module.SAGITTAL_ONLY_METRICS.items():
        metrics.mark_unavailable(metric, reason)

    metrics.step_width_norm = result.step_width_norm
    metrics.trunk_lateral_sway_norm = result.trunk_lateral_sway_norm
    metrics.cadence_spm = result.cadence_spm
    metrics.stride_time_mean_s = result.stride_time_mean_s
    metrics.n_passes = result.n_passes
    if result.cadence_spm is None:
        metrics.mark_unavailable(
            "cadence_spm",
            "the walk could not be timed reliably from this recording",
        )

    notes = notes + [
        "this recording was filmed towards the camera rather than side-on. "
        "Walking speed, step length, step-length asymmetry and time on both "
        "feet cannot be measured from this angle and are not reported. Step "
        "width and side-to-side body sway, which a side-on recording cannot "
        "see at all, are reported instead.",
        "these measurements are not comparable with those from side-on "
        "recordings and are kept separate when tracking change over time.",
        *result.notes,
    ]

    return SessionAnalysis(
        metrics=metrics, angles=AngleCurves(percent=np.linspace(0, 100, 101)),
        direction_method="coronal", view=view, notes=notes,
    )


_SEGMENT_TRAIT_SPREAD = {
    "torso_to_leg": 0.03, "thigh_to_shank": 0.05,
    "upper_arm_to_forearm": 0.06, "head_to_torso": 0.04,
    "shoulder_to_hip_width": 0.06,
}


def _signature_distance(first: dict, second: dict) -> tuple[float, int] | None:
    terms = []
    for trait in BODY_TRAITS:
        a = (first.get("body") or {}).get(trait)
        b = (second.get("body") or {}).get(trait)
        if a is not None and b is not None:
            terms.append(((a - b) / _SEGMENT_TRAIT_SPREAD[trait]) ** 2)
    if len(terms) < 2:
        return None
    return float(np.sqrt(np.mean(terms))), len(terms)


def _segment_groups(segments, signatures, fps, cfg):
    """Group separated segments that plausibly belong to same person."""
    merge_gap = float(cfg.get("segmentation.segment_merge_gap_s", 1.5))
    different_distance = float(cfg.get(
        "segmentation.segment_different_distance", 2.0))
    groups: list[list[int]] = []
    for index, segment in enumerate(segments):
        placed = False
        for group in groups:
            for other in group:
                gap_s = abs(segment[0] - segments[other][1]) / fps if fps else 0
                measured = _signature_distance(
                    signatures[index], signatures[other])
                clearly_different = (
                    measured is not None and measured[1] >= 3
                    and measured[0] > different_distance)
                if gap_s <= merge_gap and not clearly_different:
                    group.append(index)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            groups.append([index])
    return groups


def analyse(extraction, cfg: Config) -> SessionAnalysis:
    """Run segmentation and feature extraction over a completed extraction."""
    series = extraction.series
    metrics = SessionMetrics()
    notes: list[str] = []

    # Which plane the walk was filmed in decides which pipeline can run at all.
    # This has to come first: the sagittal path does not fail on a
    # towards-camera clip, it succeeds on a signal that is mostly projection
    # artefact and reports a confident step-length asymmetry from it.
    view = extraction.view or view_module.classify_view(series, cfg)
    if view.kind == view_module.CORONAL:
        return _analyse_coronal(extraction, cfg, view, notes)

    sign, method, agreement = direction_module.anterior_sign(series)
    if method == "assumed":
        notes.append(
            "the direction the subject is facing could not be determined from the "
            "landmarks; left-to-right was assumed, which may reverse heel strike "
            "and toe-off"
        )
    elif agreement < 0.85:
        notes.append(
            f"direction of travel was resolved from {method} with only "
            f"{agreement:.0%} frame agreement"
        )

    interruption = direction_module.detect_interruption(
        series, extraction.segments, cfg)
    if interruption["interrupted"]:
        notes.append(
            f"interrupted walk: stationary gap of {interruption['gap_s']:.1f}s "
            "between walking fragments; metrics are provisional and this walk "
            "is excluded from baseline/recent pooling")
    passes = direction_module.find_passes(series, cfg, extraction.segments)
    if not passes:
        metrics.n_passes = 0
        for metric in ("gait_speed_mps", "stride_time_cv_pct",
                       "step_length_asymmetry_pct", "cadence_spm",
                       "double_support_pct", "trunk_ap_sway_norm"):
            metrics.mark_unavailable(
                metric, "no usable walking pass was found in this recording"
            )
        return SessionAnalysis(
            metrics=metrics, angles=AngleCurves(percent=np.linspace(0, 100, 101)),
            direction_method=method, view=view,
            interrupted=bool(interruption["interrupted"]),
            interruption_gap_s=float(interruption["gap_s"]),
            discarded_pass_fragments=int(interruption["discarded_pass_fragments"]),
            notes=notes + [
                "no walking pass could be segmented; the subject may not be fully "
                "visible, or the walk may be too short"
            ],
        )

    all_events: list[GaitEvent] = []
    all_cycles: list[GaitCycle] = []
    agreements: list[float] = []

    for index, walk_pass in enumerate(passes):
        event_set: EventSet = detect_events(series, walk_pass, cfg)
        all_events.extend(event_set.events)
        all_cycles.extend(
            cycles_module.build_cycles(series, walk_pass, index, event_set, cfg)
        )
        if event_set.agreement_ms is not None:
            agreements.append(event_set.agreement_ms)
        if event_set.note:
            notes.append(event_set.note)

    all_cycles.sort(key=lambda c: c.t_start)
    selected_segment = None
    selected_segments: list[tuple[int, int]] = []
    discarded_segments = 0
    if len(extraction.segments) > 1 and not bool(cfg.get(
            "segmentation.combine_separated_segments", False)):
        def segment_index_for_pass(walk_pass):
            for index, segment in enumerate(extraction.segments):
                if walk_pass.start_frame < segment[1] and \
                        walk_pass.end_frame > segment[0]:
                    return index
            return None

        signatures = []
        for start_frame, stop_frame in extraction.segments:
            mask = np.zeros(series.n_frames, dtype=bool)
            mask[start_frame:stop_frame] = True
            signatures.append(walk_signature(
                series, None, view.kind if view else None, cfg,
                frame_mask=mask))
        groups = _segment_groups(
            extraction.segments, signatures, series.fps, cfg)
        if len(groups) > 1:
            valid_by_segment = [0] * len(extraction.segments)
            for cycle in all_cycles:
                if cycle.valid and 0 <= cycle.pass_index < len(passes):
                    segment_index = segment_index_for_pass(
                        passes[cycle.pass_index])
                    if segment_index is not None:
                        valid_by_segment[segment_index] += 1
            selected_group = max(
                groups,
                key=lambda group: (
                    sum(valid_by_segment[i] for i in group),
                    sum(extraction.segments[i][1] - extraction.segments[i][0]
                        for i in group)))
            selected_segments = [
                extraction.segments[i] for i in selected_group]
            selected_segment = selected_segments[0]
            discarded_segments = (
                len(extraction.segments) - len(selected_segments))
            keep_passes = {
                index for index, walk_pass in enumerate(passes)
                if segment_index_for_pass(walk_pass) in selected_group
            }
            remap = {old: new for new, old in enumerate(sorted(keep_passes))}
            passes = [passes[old] for old in sorted(keep_passes)]
            kept_cycles = []
            for cycle in all_cycles:
                if cycle.pass_index in remap:
                    cycle.pass_index = remap[cycle.pass_index]
                    kept_cycles.append(cycle)
            all_cycles = kept_cycles
            all_events = [
                event for event in all_events
                if any(start <= event.frame < stop
                       for start, stop in selected_segments)]
            notes.append(
                "this clip contained walking segments separated by a "
                "long gap or different body proportions, which may be "
                "different people "
                "entering during the recorder cooldown; only the matching "
                "segment group with the most valid strides was measured and "
                f"{discarded_segments} other segment(s) were discarded")
    walk_zone = apply_walk_zone(series, all_events, all_cycles, extraction, cfg)
    if walk_zone.get("enabled"):
        if walk_zone.get("summary"):
            notes.append("walk zone: " + walk_zone["summary"])
        if walk_zone.get("low_confidence"):
            notes.append(
                "more than half of included strides used the ankle fallback "
                "for footfall position, so this walk is low confidence")
        if walk_zone.get("withheld"):
            notes.append(
                f"only {walk_zone['included_strides']} strides fell inside "
                f"the floor rectangle; at least {walk_zone['min_strides']} "
                "are needed, so gait metrics are withheld")
        elif walk_zone.get("included_strides", 0) < walk_zone.get(
                "baseline_min_strides", 4):
            notes.append(
                f"only {walk_zone['included_strides']} strides fell inside "
                "the floor rectangle; metrics are reported provisionally "
                "but this walk is not baseline-eligible")
    summary = cycles_module.summarise(all_cycles)
    camera_side = next((p.camera_side for p in passes if p.camera_side), None)

    metrics.n_passes = len(passes)
    metrics.n_strides_total = summary["n_total"]
    metrics.n_strides_valid = summary["n_valid"]

    _fill_temporal(metrics, all_events, all_cycles, cfg, series.fps, notes,
                   drop_rate_pct=series.video.drop_rate_pct)
    _fill_spatial(metrics, extraction, series, all_events, all_cycles, passes,
                  cfg, camera_side, notes, walk_zone=walk_zone)
    _fill_trunk(metrics, series, all_cycles, passes, notes)

    if walk_zone.get("withheld"):
        reason = (
            f"only {walk_zone['included_strides']} strides fell inside the "
            f"floor rectangle; at least {walk_zone['min_strides']} are needed")
        for metric in (*CORE_METRICS, "step_time_asymmetry_pct"):
            metrics.mark_unavailable(metric, reason)
        metrics.stride_time_mean_s = None
        metrics.stride_time_sd_s = None
    _check_internal_consistency(metrics, notes)
    _check_limb_interleaving(all_cycles, metrics, notes)
    if not interruption["interrupted"]:
        reference_cadence = independent_cadence_spm(series, cfg)
        _check_against_independent_cadence(metrics, reference_cadence, notes)

    if summary["n_valid"] < int(cfg["features.min_cycles_for_session"]):
        notes.append(
            f"only {summary['n_valid']} valid strides were recovered from "
            f"{summary['n_total']} detected; session metrics are weakly supported"
        )

    curves = angles_module.cycle_curves(series, all_cycles, passes, cfg)

    return SessionAnalysis(
        metrics=metrics,
        angles=curves,
        passes=passes,
        events=all_events,
        cycles=all_cycles,
        cycle_summary=summary,
        range_of_motion=angles_module.range_of_motion(curves),
        direction_method=method,
        view=view,
        camera_side=camera_side,
        event_agreement_ms=float(np.mean(agreements)) if agreements else None,
        walk_zone=walk_zone,
        selected_segment=selected_segment,
        selected_segments=selected_segments,
        discarded_segments=discarded_segments,
        interrupted=bool(interruption["interrupted"]),
        interruption_gap_s=float(interruption["gap_s"]),
        discarded_pass_fragments=int(interruption["discarded_pass_fragments"]),
        notes=notes,
    )


def _check_internal_consistency(metrics: SessionMetrics, notes: list[str]) -> None:
    """Cross-check two measures that are derived independently but must agree.

    Cadence comes from intervals between successive heel strikes on alternating
    feet; stride time comes from intervals between heel strikes on the *same*
    foot. In any real walk one stride is two steps, so cadence must be close to
    ``120 / stride_time``. When they disagree, heel strikes are being
    double-counted or missed, and the timing metrics are unreliable even though
    each one looks plausible in isolation. Without this check that failure is
    invisible.
    """
    cadence = metrics.cadence_spm
    stride = metrics.stride_time_mean_s
    if cadence is None or not stride:
        return

    expected = 120.0 / stride
    error = abs(cadence - expected) / expected
    if error <= 0.15:
        return

    explanation = (
        f"cadence ({cadence:.0f} steps/min) and mean stride time ({stride:.2f}s) "
        f"are inconsistent -- one stride should equal two steps, implying "
        f"{expected:.0f} steps/min. Heel strikes are probably being "
        f"{'missed' if cadence < expected else 'double-counted'}, so the timing "
        "metrics from this recording are unreliable."
    )
    notes.append(explanation)
    for metric in ("cadence_spm", "stride_time_cv_pct", "double_support_pct"):
        if metrics.value(metric) is not None:
            metrics.low_confidence_metrics[metric] = explanation


def _check_against_independent_cadence(
    metrics: SessionMetrics, reference: float | None, notes: list[str]
) -> None:
    """Compare pipeline cadence against the label-free ankle-separation count.

    The two share no code path: one comes from per-limb Zeni events on a
    pelvis-relative signal, the other from counting peaks in the absolute
    distance between the ankles. Agreement is strong evidence the segmentation
    locked onto the real rhythm; disagreement is the clearest available signal
    that it did not.
    """
    cadence = metrics.cadence_spm
    if cadence is None or reference is None or reference <= 0:
        return

    error = abs(cadence - reference) / reference
    if error <= 0.15:
        return

    explanation = (
        f"the pipeline measured {cadence:.0f} steps/min, but an independent count "
        f"of leg-split events gives {reference:.0f} steps/min ({error:.0%} apart). "
        "Gait events are probably not being detected reliably in this recording, "
        "so all timing metrics should be treated as unreliable."
    )
    notes.append(explanation)
    for metric in ("cadence_spm", "stride_time_cv_pct", "double_support_pct",
                   "step_time_asymmetry_pct"):
        if metrics.value(metric) is not None:
            metrics.low_confidence_metrics[metric] = explanation


def _check_limb_interleaving(
    cycles: list[GaitCycle], metrics: SessionMetrics, notes: list[str]
) -> None:
    """Verify that the two limbs alternate, as walking requires.

    In any real gait the opposite foot strikes near the middle of the stride, so
    the contralateral heel strike should sit around 50% of the cycle. A value
    near 0% or 100% means the two limbs are not being distinguished -- MediaPipe
    assigns left and right anatomically, and it can swap them when the subject
    has little visual texture to separate the legs (a plain silhouette is the
    worst case). Undetected, that inflates asymmetry and halves stride time while
    every metric still looks individually plausible.
    """
    valid = [c for c in cycles if c.valid and c.duration_s > 0]
    phases = [
        (c.contra_heel_strike_t - c.t_start) / c.duration_s
        for c in valid if c.contra_heel_strike_t is not None
    ]

    if len(phases) < 3:
        # Silence here would be the wrong answer. If strides were found but the
        # opposite foot was never seen to strike inside any of them, the two
        # limbs are not being separated at all -- the most likely cause of which
        # is both "legs" being tracked onto the same one.
        if len(valid) >= 3:
            explanation = (
                f"{len(valid)} strides were found, but the opposite foot was not "
                "seen to strike within them, so the two legs are not being tracked "
                "separately. Left/right measurements and double-support time "
                "cannot be trusted from this recording."
            )
            notes.append(explanation)
            for metric in ("step_length_asymmetry_pct", "step_time_asymmetry_pct",
                           "double_support_pct"):
                if metrics.value(metric) is not None:
                    metrics.low_confidence_metrics[metric] = explanation
        return

    median_phase = float(np.median(phases))
    if 0.25 <= median_phase <= 0.75:
        return

    explanation = (
        f"the opposite foot strikes at {median_phase:.0%} of the stride rather "
        "than near the middle, so the two legs are probably not being told apart "
        "reliably. Left/right measurements from this recording, including "
        "asymmetry, should not be trusted."
    )
    notes.append(explanation)
    for metric in ("step_length_asymmetry_pct", "step_time_asymmetry_pct",
                   "double_support_pct"):
        if metrics.value(metric) is not None:
            metrics.low_confidence_metrics[metric] = explanation


# --------------------------------------------------------------------------
# metric groups
# --------------------------------------------------------------------------
def _fill_temporal(
    metrics: SessionMetrics, events, cycles, cfg: Config, fps: float, notes: list[str],
    *, drop_rate_pct: float = 0.0,
) -> None:
    result = variability_module.stride_time_variability(
        cycles, cfg, fps, drop_rate_pct=drop_rate_pct
    )
    metrics.stride_time_mean_s = result.mean_s
    metrics.stride_time_sd_s = result.sd_s
    if result.cv_pct is None:
        metrics.mark_unavailable("stride_time_cv_pct", result.unavailable_reason or "")
    else:
        metrics.stride_time_cv_pct = result.cv_pct
        if result.low_confidence_reason:
            metrics.low_confidence_metrics["stride_time_cv_pct"] = (
                result.low_confidence_reason
            )

    cadence = spatiotemporal.cadence_spm(events, cycles)
    if cadence is None:
        metrics.mark_unavailable(
            "cadence_spm",
            "fewer than three heel strikes fell inside valid strides, so step "
            "intervals could not be measured",
        )
    else:
        metrics.cadence_spm = cadence

    double_support, n_used = spatiotemporal.double_support_pct(cycles)
    if double_support is None:
        metrics.mark_unavailable(
            "double_support_pct",
            "no stride had a complete set of heel-strike and toe-off events on "
            "both feet, which double-support time requires",
        )
    else:
        metrics.double_support_pct = double_support
        if n_used < 3:
            metrics.low_confidence_metrics["double_support_pct"] = (
                f"based on only {n_used} strides"
            )


def _fill_spatial(
    metrics: SessionMetrics, extraction, series, events, cycles, passes,
    cfg: Config, camera_side, notes: list[str], walk_zone: dict | None = None,
) -> None:
    measures = spatiotemporal.step_measures(series, events, cycles, passes)
    result = asymmetry_module.compute(measures, camera_side=camera_side)

    if result.step_length_pct is None or min(result.n_steps.values(), default=0) < 2:
        reason = result.unavailable_reason or (
            "asymmetry needs at least 2 steps per side")
        metrics.mark_unavailable("step_length_asymmetry_pct", reason)
        metrics.mark_unavailable("step_time_asymmetry_pct", reason)
    else:
        metrics.step_length_asymmetry_pct = result.step_length_pct
        metrics.step_time_asymmetry_pct = result.step_time_pct
        notes_here = [result.note] if result.note else []
        if result.step_length_lower_pct is not None:
            metrics.lower_bounds["step_length_asymmetry_pct"] = result.step_length_lower_pct
            per_side = min(result.n_steps.values())
            if result.step_length_pct - result.step_length_lower_pct > 3.0:
                notes_here.append(
                    f"based on only {per_side} steps per leg, so differences of up "
                    f"to about {result.step_length_pct - result.step_length_lower_pct:.0f} "
                    "points can come from ordinary step-to-step variation"
                )
        if notes_here:
            metrics.low_confidence_metrics["step_length_asymmetry_pct"] = "; ".join(notes_here)

    # --- gait speed: three independent preconditions ---------------------
    speed = extraction.speed
    check = extraction.calibration_check
    if not speed.feasible:
        metrics.mark_unavailable("gait_speed_mps", speed.reason or "")
        return
    if not check.usable:
        reason = check.reason or "calibration unavailable"
        # Some calibration reasons already say that scale-free metrics survive;
        # appending the same reassurance again just reads as noise.
        if "unaffected" not in reason:
            reason += " -- the timing metrics are unaffected by this"
        metrics.mark_unavailable("gait_speed_mps", reason)
        return

    if walk_zone and walk_zone.get("enabled") and walk_zone.get("boundary_rule") == "strict":
        value = spatiotemporal.gait_speed_from_cycles(cycles)
        reason = None if value is not None else "no included stride had a measured footfall distance"
    else:
        value, reason = spatiotemporal.gait_speed_mps(
            series, passes, cfg, extraction.calibration
        )
    if value is None:
        metrics.mark_unavailable("gait_speed_mps", reason or "")
    else:
        metrics.gait_speed_mps = value
        if extraction.calibration.method == "two_point":
            metrics.low_confidence_metrics["gait_speed_mps"] = (
                "derived from a single-scalar pixel scale, which is exact only in "
                "the plane of the calibration reference; a 4-point floor "
                "homography removes the remaining perspective error"
            )


def _fill_trunk(metrics: SessionMetrics, series, cycles, passes, notes: list[str]) -> None:
    result = trunk_module.compute(series, cycles, passes)
    if result.ap_sway_norm is None:
        metrics.mark_unavailable("trunk_ap_sway_norm", result.unavailable_reason or "")
    else:
        metrics.trunk_ap_sway_norm = result.ap_sway_norm
        metrics.low_confidence_metrics["trunk_ap_sway_norm"] = result.note or ""
    if result.note and result.note not in notes:
        notes.append(result.note)
