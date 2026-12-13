"""Recording diagnostics: why a session failed, and what to change next time.

The metrics layer already refuses to report what it cannot measure, and says so
-- "only 3 valid strides were recovered; at least 10 are needed". That is honest
but it states the *symptom*. Whoever recorded the video is left guessing which
part of their setup caused it, and guessing wrong means the next recording fails
the same way.

This module inspects the recording itself and names causes. Each check measures
a property of the video that a person can actually change -- how big the subject
is in frame, whether the camera is side-on, whether clothing is hiding the lower
legs -- and pairs it with the specific action that fixes it.

Two rules keep this useful rather than noisy:

* **Every diagnostic must be actionable.** "Low landmark confidence" is not a
  diagnostic, it is a restatement of the failure. "The subject fills 31% of the
  frame height; record from about half this distance" is.
* **Ranked, not listed.** A recording with eight problems usually has one that
  dominates. Diagnostics carry a severity and are ordered, so the app can lead
  with the single change that will help most.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from ..config import Config
from ..pose.schema import GAIT_CRITICAL, HIPS, PL, SHOULDERS, SIDE_LANDMARKS
from ..pose.to_pixels import leg_length_px
from . import view as view_module
from .active import active_frame_mask

Severity = Literal["blocker", "major", "minor"]

_SEVERITY_ORDER = {"blocker": 0, "major": 1, "minor": 2}

#: Ratio of shoulder width to trunk height in an adult, from standard
#: anthropometry (biacromial breadth ~0.23 of stature, shoulder-to-hip ~0.29).
#: Used to turn the observed horizontal shoulder separation into an estimate of
#: how far the camera sits from a true side-on view.
SHOULDER_TRUNK_RATIO = 0.79


@dataclass
class Diagnostic:
    """One identified problem with the recording."""

    code: str
    severity: Severity
    title: str
    detail: str  # what was measured, in plain language
    fix: str  # what to do differently
    measured: dict = field(default_factory=dict)

    @property
    def rank(self) -> int:
        return _SEVERITY_ORDER[self.severity]


@dataclass
class RecordingReport:
    """All diagnostics for one recording, most important first."""

    diagnostics: list[Diagnostic] = field(default_factory=list)
    measurements: dict = field(default_factory=dict)

    @property
    def blockers(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "blocker"]

    @property
    def headline(self) -> Optional[Diagnostic]:
        """The single change most likely to fix the recording."""
        return self.diagnostics[0] if self.diagnostics else None

    @property
    def is_clean(self) -> bool:
        return not self.diagnostics

    @property
    def no_coherent_person(self) -> bool:
        return any(d.code == "no_coherent_person" for d in self.diagnostics)

    def codes(self) -> list[str]:
        return [d.code for d in self.diagnostics]


def diagnose(extraction, analysis, cfg: Config) -> RecordingReport:
    """Inspect a recording and report actionable problems with it."""
    # The dropped-frame thresholds live under ``video`` beside the rest of the
    # timing settings; they are carried in here rather than duplicated.
    section = cfg.section("diagnostics").with_overrides({
        key: cfg[f"video.{key}"]
        for key in ("timing_warn_drop_rate_pct", "timing_lowconf_drop_rate_pct")
    })
    series = extraction.series
    raw = extraction.raw
    leg_px = leg_length_px(series)
    active = active_frame_mask(
        len(raw.detected), cycles=getattr(analysis, "cycles", None),
        passes=getattr(analysis, "passes", None),
        segments=getattr(extraction, "segments", None), detected=raw.detected)
    if not active.any():
        active = np.ones(len(raw.detected), dtype=bool)
    detection_rate = float(np.mean(raw.detected[active])) if active.any() else 0.0
    nose = series.point(PL.NOSE)
    ankle_y = np.nanmin(
        series.xy[:, [int(PL.LEFT_ANKLE), int(PL.RIGHT_ANKLE)], 1], axis=1)
    heights = (nose[:, 1] - ankle_y)[active]
    heights = heights[np.isfinite(heights)]
    subject_px = (float(np.median(heights)) if heights.size and extraction.subject_px_height > 0 else extraction.subject_px_height)

    measurements: dict = {
        "subject_height_px": subject_px,
        "subject_height_frac": _safe_div(subject_px, series.video.height),
        "active_frames": int(np.sum(active)),
        "clip_frames": int(len(raw.detected)),
        "_active_mask": active,
        "leg_length_px": leg_px,
        "frame_height": series.video.height,
        "detection_rate": detection_rate,
        "clip_detection_rate": raw.detection_rate,
    }

    checks = (
        _check_coronal_view,
        _check_subject_size,
        _check_framing,
        _check_camera_angle,
        _check_clothing_occlusion,
        _check_foot_tracking_noise,
        _check_identity_switches,
        _check_camera_shake,
        _check_walk_length,
        _check_frame_rate,
        _check_dropped_frames,
        # Last: this combines measurements made by the checks above.
        _check_coherent_person,
    )

    found: list[Diagnostic] = []
    for check in checks:
        result = check(extraction, analysis, series, raw, leg_px, section, measurements)
        if result is None:
            continue
        found.extend(result if isinstance(result, list) else [result])

    found.sort(key=lambda d: d.rank)
    measurements.pop("_active_mask", None)
    return RecordingReport(diagnostics=found, measurements=measurements)


# --------------------------------------------------------------------------
# individual checks
# --------------------------------------------------------------------------

def _check_coronal_view(extraction, analysis, series, raw, leg_px, cfg, out):
    """The camera was facing the walk rather than standing side-on to it.

    This is the one framing mistake that costs most of the measurement rather
    than degrading it. The walking direction ends up pointing along the camera
    axis, where the image cannot resolve it, so step length, gait speed and
    everything built on heel strike and toe-off are gone -- not foreshortened,
    gone. It is reported as a blocker for that reason, even though the clip
    still yields step width and side-to-side sway, which a side-on recording
    could not have given at all.

    The classification is made in features/session.py, which needs it before it
    can decide which pipeline to run; this check reports what was decided
    rather than deciding it again.
    """
    view = getattr(analysis, "view", None)
    if view is None:
        return None
    out.update(view.measurements)
    if view.kind != view_module.CORONAL:
        return None

    return Diagnostic(
        code="coronal_view",
        severity="blocker",
        title="Camera was facing the walk instead of side-on to it",
        detail=(
            "The person walks towards and away from the camera, so their "
            "direction of travel points straight at the lens. Distances along "
            "that direction cannot be recovered from the image, which rules "
            "out walking speed, step length, step-length asymmetry and time on "
            "both feet. Step width and side-to-side body sway were measured "
            "instead -- a side-on recording cannot see either."
        ),
        fix=(
            "Stand to one side of the walking path, level with its middle, and "
            "film the person crossing the frame from one edge to the other. "
            "Keep the whole body in shot for the full walk."
        ),
        measured=view.measurements,
    )


def _check_subject_size(extraction, analysis, series, raw, leg_px, cfg, out):
    """How many pixels tall the subject is, which caps all downstream precision.

    Everything the tool measures comes from where the foot landmarks sit, and
    their error in pixels is roughly fixed regardless of subject size. So the
    *relative* error -- which is what matters for a step length or a heel-strike
    time -- scales inversely with how big the subject is. A subject 150 px tall
    has a leg about 75 px long and a heel excursion of maybe 25 px, at which
    point a 2 px landmark wobble is 8% of the measurement.
    """
    height_frac = out["subject_height_frac"]
    min_frac = float(cfg["min_subject_height_frac"])
    min_leg = float(cfg["min_leg_length_px"])

    if not np.isfinite(height_frac) or height_frac <= 0:
        return None
    leg_ok = (not np.isfinite(leg_px)) or leg_px >= min_leg
    if height_frac >= min_frac and leg_ok:
        return None

    factor = min_frac / height_frac if height_frac > 0 else 2.0
    severity: Severity = "blocker" if height_frac < 0.6 * min_frac else "major"

    return Diagnostic(
        code="subject_too_small",
        severity=severity,
        title="Subject is too small in the frame",
        detail=(
            f"The person fills {height_frac:.0%} of the frame height "
            f"({out['subject_height_px']:.0f} px of {out['frame_height']} px), "
            f"giving a leg roughly {leg_px:.0f} px long. Foot position can only be "
            "located to within a pixel or two, so at this size that error is a "
            "large share of every step measurement."
        ),
        fix=(
            f"Fill at least {min_frac:.0%} of the frame height with the person -- "
            f"roughly {factor:.1f}x closer than this recording, or zoomed in that "
            "much. Frame them head to floor with a little room to spare, and keep "
            "the whole walk inside that framing."
        ),
        measured={"subject_height_frac": height_frac, "leg_length_px": leg_px},
    )


def _check_framing(extraction, analysis, series, raw, leg_px, cfg, out):
    """Whether the subject is fully inside the frame, and for how much of the clip."""
    height, width = series.video.height, series.video.width
    critical = list(GAIT_CRITICAL)
    diagnostics: list[Diagnostic] = []

    inside = (
        (series.xy[:, critical, 0] > 2)
        & (series.xy[:, critical, 0] < width - 2)
        & (series.xy[:, critical, 1] > 2)
        & (series.xy[:, critical, 1] < height - 2)
    )
    present = np.isfinite(series.xy[:, critical, :]).all(axis=2)
    fully_visible = (inside & present).all(axis=1)
    active = out.get("_active_mask")
    if active is None or len(active) != len(fully_visible) or not np.any(active):
        active = np.ones(len(fully_visible), dtype=bool)
    visible_frac = float(np.mean(fully_visible[active])) if np.any(active) else 0.0
    out["fully_visible_frac"] = visible_frac

    min_frac = float(cfg["min_fully_visible_frac"])
    if visible_frac < min_frac:
        usable_s = visible_frac * float(np.sum(active)) / max(series.fps, 1.0)
        severity: Severity = "blocker" if visible_frac < 0.35 else "major"
        diagnostics.append(Diagnostic(
            code="subject_not_in_frame",
            severity=severity,
            title="Subject is only in frame for part of the recording",
            detail=(
                "All the joints needed for gait measurement are visible in only "
                f"{visible_frac:.0%} of walking frames -- about {usable_s:.1f}s "
                "of usable walking. Empty pre-roll and tail frames are excluded."
            ),
            fix=(
                "Start recording once the person is already fully in shot and "
                "walking, and stop only after they have finished. Either trim the "
                "entering and leaving from the clip, or widen the framing so the "
                "whole walk stays inside it."
            ),
            measured={"fully_visible_frac": visible_frac, "usable_seconds": usable_s},
        ))

    # Feet specifically: clipped at the bottom edge is common when the camera is
    # aimed at the torso rather than at the whole body.
    feet = [int(SIDE_LANDMARKS[s][j]) for s in ("left", "right")
            for j in ("heel", "foot_index")]
    foot_y = series.xy[:, feet, 1]
    # At or past the frame edge, in pixels -- not "within a few percent of the
    # height". A tightly framed subject legitimately has their feet close to the
    # bottom edge, and that is good framing rather than a fault.
    near_bottom = np.isfinite(foot_y) & (foot_y < 2.0)
    clipped = near_bottom.any(axis=1)
    clipped_frac = float(np.mean(clipped[active])) if np.any(active) else 0.0
    out["feet_clipped_frac"] = clipped_frac

    if clipped_frac > 0.10:
        diagnostics.append(Diagnostic(
            code="feet_clipped",
            severity="major",
            title="The feet leave the bottom of the frame",
            detail=(
                f"A foot is at or past the bottom edge in {clipped_frac:.0%} of "
                "frames. Heel strike and toe-off are both detected from foot "
                "position, so neither can be found while the feet are cut off."
            ),
            fix=(
                "Tilt the camera down, or step back, so the floor under the person "
                "stays visible for the whole walk."
            ),
            measured={"feet_clipped_frac": clipped_frac},
        ))

    return diagnostics


def _check_camera_angle(extraction, analysis, series, raw, leg_px, cfg, out):
    """How far the camera is from a true side-on view.

    In a side-on view one shoulder hides the other, so their horizontal
    separation collapses towards zero; as the camera swings round to the front,
    the separation opens up towards the person's real shoulder width. Comparing
    the observed separation against the width implied by their trunk height
    estimates the viewing angle.

    This matters because every spatial measure is a projection onto the image
    plane. At 30 degrees off side-on, horizontal distances read about 13% short;
    at 45 degrees, 29% short. Timing is barely affected, which is why an oblique
    recording can produce a sensible cadence next to a badly understated step
    length -- and why that combination is worth naming rather than leaving the
    operator to wonder.
    """
    shoulder_sep = np.abs(
        series.point(SHOULDERS[0])[:, 0] - series.point(SHOULDERS[1])[:, 0]
    )
    trunk = np.abs(
        series.midpoint(*SHOULDERS)[:, 1] - series.midpoint(*HIPS)[:, 1]
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = shoulder_sep / (SHOULDER_TRUNK_RATIO * trunk)
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size < 10:
        return None

    sine = float(np.clip(np.median(ratio), 0.0, 1.0))
    angle_deg = float(np.degrees(np.arcsin(sine)))
    out["camera_angle_deg"] = angle_deg

    limit = float(cfg["max_sagittal_deviation_deg"])
    if angle_deg <= limit:
        return None

    shortening = 1.0 - float(np.cos(np.radians(angle_deg)))
    severity: Severity = "blocker" if angle_deg > 55 else "major"
    return Diagnostic(
        code="oblique_camera_angle",
        severity=severity,
        title="Camera is not side-on to the walking direction",
        detail=(
            f"The view is roughly {angle_deg:.0f} degrees away from a true side-on "
            "angle, where it would read near zero. At this angle horizontal "
            f"distances are foreshortened by about {shortening:.0%}, so step "
            "length and gait speed read short even when the timing is right."
        ),
        fix=(
            "Stand level with the middle of the walking path and aim the camera "
            "square at it, so the person crosses the frame from one side to the "
            "other rather than moving towards or away from you."
        ),
        measured={"camera_angle_deg": angle_deg, "foreshortening": shortening},
    )


def _check_clothing_occlusion(extraction, analysis, series, raw, leg_px, cfg, out):
    """Lower-leg landmarks much less visible than the torso.

    This is the signature of loose or flowing clothing. Pose estimation still
    reports a position for a hidden knee or ankle -- it infers one from the rest
    of the body -- so the failure is not a gap in the data but a confidently
    wrong number, which is considerably worse. The visibility score is what
    exposes it.
    """
    upper = [int(PL.LEFT_SHOULDER), int(PL.RIGHT_SHOULDER),
             int(PL.LEFT_HIP), int(PL.RIGHT_HIP)]
    lower = [int(SIDE_LANDMARKS[s][j]) for s in ("left", "right")
             for j in ("knee", "ankle", "heel", "foot_index")]

    seen = raw.detected
    if seen.sum() < 10:
        return None
    upper_vis = float(np.mean(raw.visibility[seen][:, upper]))
    lower_vis = float(np.mean(raw.visibility[seen][:, lower]))
    ratio = _safe_div(lower_vis, upper_vis)
    out["lower_upper_visibility_ratio"] = ratio
    out["lower_body_visibility"] = lower_vis

    min_ratio = float(cfg["min_lower_upper_visibility_ratio"])
    if not np.isfinite(ratio) or ratio >= min_ratio:
        return None

    severity: Severity = "blocker" if lower_vis < 0.5 else "major"
    return Diagnostic(
        code="lower_body_occluded",
        severity=severity,
        title="Legs and feet are poorly visible",
        detail=(
            f"The tracker is {lower_vis:.2f} confident about knees, ankles and "
            f"feet against {upper_vis:.2f} for the torso, a ratio of {ratio:.2f}. "
            "Something is hiding the lower legs -- long flowing clothing is the "
            "usual cause, and a dim or cluttered floor does it too. Hidden joints "
            "are estimated rather than seen, so they yield confident but wrong "
            "positions."
        ),
        fix=(
            "Record with the lower legs and ankles visible: fitted trousers, "
            "leggings, shorts, or loose trousers rolled up. Make sure the floor is "
            "lit and the feet are not against a similarly coloured background."
        ),
        measured={"lower_body_visibility": lower_vis,
                  "upper_body_visibility": upper_vis, "ratio": ratio},
    )


def _check_foot_tracking_noise(extraction, analysis, series, raw, leg_px, cfg, out):
    """Frame-to-frame jitter in the heel trajectory, relative to leg length.

    A real heel moves smoothly. High-frequency jitter is the tracker guessing,
    and since heel strike is detected from the peak of this signal, jitter
    becomes error in every stride time. Measured as deviation from a lightly
    smoothed copy of the same trajectory, so a genuinely fast swing does not
    count as noise.
    """
    if not np.isfinite(leg_px) or leg_px <= 0:
        return None

    residuals = []
    for side in ("left", "right"):
        heel = series.joint(side, "heel")[:, 0]
        finite = np.isfinite(heel)
        if finite.sum() < 20:
            continue
        values = heel[finite]
        # Three-point moving average: removes single-frame spikes only.
        smoothed = np.convolve(values, np.ones(3) / 3, mode="same")
        residuals.append(np.abs(values - smoothed)[1:-1])

    if not residuals:
        return None
    jitter = float(np.median(np.concatenate(residuals)) / leg_px)
    out["foot_jitter_norm"] = jitter

    limit = float(cfg["max_foot_jitter_norm"])
    if jitter <= limit:
        return None

    return Diagnostic(
        code="noisy_foot_tracking",
        severity="major",
        title="Foot tracking is unsteady",
        detail=(
            f"The heel position jumps about by {jitter:.1%} of leg length between "
            f"consecutive frames, where a steady recording sits under {limit:.1%}. "
            "Heel strike is found from the peak of this signal, so the noise goes "
            "straight into the stride timings."
        ),
        fix=(
            "Usually more light, or a larger subject in frame. Motion blur from a "
            "slow shutter in dim conditions is the most common cause -- record in "
            "brighter light, or outdoors in shade."
        ),
        measured={"foot_jitter_norm": jitter},
    )


def _check_identity_switches(extraction, analysis, series, raw, leg_px, cfg, out):
    """Implausible jumps in body position, meaning the tracker changed person.

    Only one person is tracked. With bystanders in shot the tracker can move to
    a different one mid-recording, and the resulting trajectory is a splice of
    two people's walks -- which produces plausible-looking numbers describing
    nobody.
    """
    if not np.isfinite(leg_px) or leg_px <= 0:
        return None

    hip = series.midpoint(*HIPS)
    finite = np.isfinite(hip).all(axis=1)
    active = out.get("_active_mask")
    if active is not None and len(active) == len(finite):
        finite &= active
    if finite.sum() < 20:
        return None
    consecutive = finite[:-1] & finite[1:]
    steps = np.linalg.norm(np.diff(hip, axis=0), axis=1)[consecutive] / leg_px
    limit = float(cfg["max_identity_jump_norm"])
    jumps = int(np.sum(steps > limit))
    out["identity_jumps"] = jumps

    if jumps == 0:
        return None

    return Diagnostic(
        code="tracking_switched_person",
        severity="blocker" if jumps > 3 else "major",
        title="Tracking jumped to a different person",
        detail=(
            f"The tracked body moved more than {limit:.0%} of a leg length within "
            f"a single frame on {jumps} occasion(s), which a walking person cannot "
            "do. The tracker has switched between people, so the measurements mix "
            "more than one person's walk."
        ),
        fix=(
            "Record with only the person being assessed in shot. If others must be "
            "present, keep them out of the frame rather than in the background of "
            "the walking path."
        ),
        measured={"identity_jumps": jumps},
    )


def _check_camera_shake(extraction, analysis, series, raw, leg_px, cfg, out):
    """Handheld wobble, as distinct from a deliberate pan."""
    motion = extraction.camera_motion
    if not motion.determinate or not np.isfinite(motion.path_px):
        return None

    width = series.video.width
    shake = float(motion.path_px - abs(motion.net_px)) / max(width, 1)
    out["camera_shake_frac"] = shake

    limit = float(cfg["max_camera_shake_frac"])
    if shake <= limit:
        return None

    return Diagnostic(
        code="camera_shake",
        severity="major",
        title="Camera was not held still",
        detail=(
            f"The background drifts back and forth across {shake:.0%} of the frame "
            "width over the recording, beyond any steady pan. Camera movement is "
            "indistinguishable from subject movement in the image, so it corrupts "
            "the distance measurements."
        ),
        fix=(
            "Put the camera on a tripod, or prop the phone against something "
            "solid. Do not hold it, and do not follow the person as they walk."
        ),
        measured={"camera_shake_frac": shake},
    )


def _check_walk_length(extraction, analysis, series, raw, leg_px, cfg, out):
    """Whether enough strides were captured, expressed as what to add."""
    view = getattr(analysis, "view", None)
    if view is not None and view.kind == view_module.CORONAL:
        # No strides were segmented, because a coronal recording has no
        # anterior axis to segment on. Reporting "not enough strides" here
        # would send the operator off to record a longer walk when the fix is
        # to move the camera -- which the coronal_view blocker already says.
        return None
    summary = analysis.cycle_summary or {}
    n_valid = int(summary.get("n_valid", 0))
    out["strides_valid"] = n_valid

    needed = int(cfg["min_strides_target"])
    if n_valid >= needed:
        return None

    stride_s = analysis.metrics.stride_time_mean_s
    shortfall = needed - n_valid
    if stride_s:
        extra = f"roughly {shortfall * stride_s:.0f}s more walking"
    else:
        extra = "a longer walk"

    severity: Severity = "blocker" if n_valid < 4 else "major"
    return Diagnostic(
        code="walk_too_short",
        severity=severity,
        title="Not enough strides captured",
        detail=(
            f"{n_valid} usable stride(s) were recovered from this recording; "
            f"{needed} are needed before stride-to-stride variability means "
            "anything. Variability is the most fall-risk-predictive measure here, "
            "and it is also the one that needs the most strides."
        ),
        fix=(
            f"Capture {extra} -- either a longer walking path, or two to three "
            "passes back and forth within the same recording. Several passes also "
            "let each leg be the near one once, which is what makes the left/right "
            "comparison trustworthy."
        ),
        measured={"strides_valid": n_valid, "strides_needed": needed},
    )


def _longest_detected_run_s(detected, fps, max_gap_s=0.10, observed=None):
    """Longest pose track, without punishing camera-dropped frames.

    ``observed`` marks rows where the camera actually delivered a picture.
    Camera-gap rows say nothing about the person, so they do not break a
    track. Brief pose misses on delivered frames are tolerated up to
    ``max_gap_s``, matching the gaps analysis interpolates across; a longer
    delivered-frame miss is real evidence and breaks the track.

    Older archives may not carry ``observed``. For those, bridge brief gaps
    only when at least half the span was detected, and never return less
    than the old strict consecutive-frame run.
    """
    if detected is None or not fps:
        return float("nan")
    detected = np.asarray(detected, dtype=bool)
    if observed is not None:
        observed = np.asarray(observed, dtype=bool)
        if len(observed) == len(detected):
            max_gap = max(0, int(round(max_gap_s * fps)))
            longest = 0.0
            strict_longest = 0
            strict_run = 0
            start = None
            last_found = None
            found_count = 0
            delivered_count = 0
            miss_run = 0

            def finish_observed():
                nonlocal longest
                if start is None or last_found is None:
                    return
                if delivered_count and found_count / delivered_count >= 0.5:
                    longest = max(
                        longest, (last_found - start + 1) / fps)

            for index, (found, delivered) in enumerate(
                    zip(detected, observed)):
                if not delivered:
                    continue
                strict_run = strict_run + 1 if found else 0
                strict_longest = max(strict_longest, strict_run)
                if found:
                    if start is None:
                        start = index
                        found_count = 0
                        delivered_count = 0
                    last_found = index
                    found_count += 1
                    delivered_count += 1
                    miss_run = 0
                elif start is not None:
                    delivered_count += 1
                    miss_run += 1
                    if miss_run > max_gap:
                        finish_observed()
                        start = None
                        last_found = None
                        found_count = 0
                        delivered_count = 0
                        miss_run = 0
            finish_observed()
            return max(longest, strict_longest / fps)

    max_gap = max(0, int(round(max_gap_s * fps)))
    longest = 0.0
    strict_longest = 0
    strict_run = 0
    start = None
    last_found = None
    found_count = 0
    gap = 0

    def finish():
        nonlocal longest
        if start is None or last_found is None:
            return
        span = last_found - start + 1
        if span and found_count / span >= 0.5:
            longest = max(longest, span / fps)

    for index, found in enumerate(detected):
        strict_run = strict_run + 1 if found else 0
        strict_longest = max(strict_longest, strict_run)
        if found:
            if start is None:
                start = index
                found_count = 0
            last_found = index
            found_count += 1
            gap = 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                finish()
                start = None
                last_found = None
                found_count = 0
                gap = 0
    finish()
    return max(longest, strict_longest / fps)


def _person_coherence_measurements(series, raw, leg_px, active=None,
                                   max_detected_gap_s=0.10):
    """Anatomy and motion evidence, independent of how clean the clip looks.

    The pose model can return a body-shaped answer for furniture.  Ordering
    and proportions are the evidence that separates that answer from a real
    person in a poor recording: shoulders stay above hips, hips above knees,
    knees above ankles, and nose-to-ankle height is roughly twice a leg.
    A seated person, pet, curtain or piece of furniture breaks one or more
    of those relationships.  A television, poster or mirror showing a real
    walker may not, so this is a coherence gate, not scene understanding.
    """
    if series is None:
        return {}
    nose = series.point(PL.NOSE)
    shoulder = series.midpoint(*SHOULDERS)
    hip = series.midpoint(*HIPS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        knee = np.nanmean(
            series.xy[:, [int(PL.LEFT_KNEE), int(PL.RIGHT_KNEE)], :], axis=1)
        ankle_y = np.nanmin(
            series.xy[:, [int(PL.LEFT_ANKLE), int(PL.RIGHT_ANKLE)], 1], axis=1)
        leg = np.nanmean([
            np.linalg.norm(
                series.joint(side, "hip") - series.joint(side, "ankle"), axis=1)
            for side in ("left", "right")
        ], axis=0)
    trunk = np.linalg.norm(shoulder - hip, axis=1)
    height = nose[:, 1] - ankle_y
    ankle_sep = np.abs(
        series.joint("left", "ankle")[:, 0]
        - series.joint("right", "ankle")[:, 0])

    def finite_median(values):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        return float(np.median(values)) if values.size else float("nan")

    def finite_percentile(values, percentile):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        return (float(np.percentile(values, percentile))
                if values.size else float("nan"))

    def order_fraction(upper, lower, valid):
        return (float(np.mean(upper[valid] > lower[valid]))
                if np.any(valid) else float("nan"))

    body_valid = (
        np.isfinite(shoulder[:, 1]) & np.isfinite(hip[:, 1])
        & np.isfinite(knee[:, 1]) & np.isfinite(ankle_y)
        & np.isfinite(leg) & (leg > 0)
    )
    if active is not None and len(active) == len(body_valid) and np.any(active):
        body_valid &= active
    nose_valid = body_valid & np.isfinite(nose[:, 1])
    order = [
        order_fraction(shoulder[:, 1], hip[:, 1], body_valid),
        order_fraction(hip[:, 1], knee[:, 1], body_valid),
        order_fraction(knee[:, 1], ankle_y, body_valid),
    ]
    leg_median = finite_median(leg[body_valid])
    height_median = finite_median(height[nose_valid])
    height_iqr = (
        finite_percentile(height[nose_valid], 75)
        - finite_percentile(height[nose_valid], 25))
    leg_iqr = (
        finite_percentile(leg[body_valid], 75)
        - finite_percentile(leg[body_valid], 25))
    ankle_iqr = (
        finite_percentile(ankle_sep[body_valid], 75)
        - finite_percentile(ankle_sep[body_valid], 25))

    longest_detected_s = _longest_detected_run_s(
        getattr(raw, "detected", None), series.fps, max_detected_gap_s,
        observed=getattr(raw, "observed", None))
    hip_x = hip[np.isfinite(hip[:, 0]), 0]

    return {
        "person_anatomy_frames": int(np.sum(body_valid)),
        "person_nose_frames": int(np.sum(nose_valid)),
        "person_order_frac": min(order) if order and np.isfinite(order).all() else float("nan"),
        "person_nose_order_frac": order_fraction(
            nose[:, 1], shoulder[:, 1], nose_valid),
        "person_height_leg_ratio": _safe_div(height_median, leg_median),
        "person_trunk_leg_ratio": _safe_div(
            finite_median(trunk[body_valid]), leg_median),
        "person_height_iqr_ratio": (
            _safe_div(height_iqr, abs(height_median))
            if np.isfinite(height_median) and height_median else float("nan")),
        "person_leg_iqr_ratio": _safe_div(leg_iqr, leg_median),
        "person_ankle_separation_iqr_leg": _safe_div(ankle_iqr, leg_median),
        "person_ankle_separation_p95_leg": _safe_div(
            finite_percentile(ankle_sep[body_valid], 95), leg_median),
        "person_hip_travel_leg_lengths": (
            _safe_div(float(np.ptp(hip_x)), leg_median)
            if hip_x.size else float("nan")),
        "person_longest_detected_s": longest_detected_s,
    }


def _check_coherent_person(extraction, analysis, series, raw, leg_px, cfg, out):
    """Reject a hallucinated body before its numbers can look like a walk.

    MediaPipe always returns a body-shaped answer when it detects anything;
    on furniture in a moving empty room, that answer can still produce gait
    cycles.  Recording failures alone do not prove a hallucination, because
    a real person can enter late, be occluded, be small in frame, or be
    filmed handheld.  The gate therefore asks first whether the tracked
    anatomy is human and upright.  Coherent anatomy rescues a poor real
    recording from being called an empty room.  Impossible anatomy rejects
    even a clean-looking static hallucination.  Ambiguous anatomy, such as a
    seated person or a partly cropped body, needs several independent
    recording, anatomy and motion failures before it is rejected.
    """
    out.update(_person_coherence_measurements(
        series, raw, leg_px, out.get("_active_mask"),
        max_detected_gap_s=float(cfg.get(
            "person_gate.max_detected_gap_s", 0.10))))
    detection_rate = float(out.get(
        "detection_rate", getattr(raw, "detection_rate", 0.0)))
    fully_visible = float(out.get("fully_visible_frac", 0.0))
    height_frac = float(out.get("subject_height_frac", float("nan")))
    identity_jumps = int(out.get("identity_jumps", 0) or 0)
    camera_shake = out.get("camera_shake_frac")
    camera_shake = float(camera_shake) if camera_shake is not None else None

    min_detection = float(cfg.get("person_gate.min_detection_rate", 0.60))
    min_visible = float(cfg.get("person_gate.min_fully_visible_frac", 0.60))
    min_height = float(cfg.get("person_gate.min_subject_height_frac", 0.10))
    max_jumps = int(cfg.get("person_gate.max_identity_jumps", 1))
    max_shake = float(cfg.get("person_gate.max_camera_shake_frac", 0.10))
    min_failed = int(cfg.get("person_gate.min_failed_checks", 3))
    coherent_order = float(cfg.get("person_gate.coherent_order_frac", 0.80))
    incoherent_order = float(cfg.get("person_gate.incoherent_order_frac", 0.50))
    min_anatomy_frames = int(cfg.get("person_gate.min_anatomy_frames", 10))
    coherent_min_height_leg = float(cfg.get(
        "person_gate.coherent_min_height_leg_ratio",
        cfg.get("person_gate.min_height_leg_ratio", 1.35)))
    coherent_max_height_leg = float(cfg.get(
        "person_gate.coherent_max_height_leg_ratio",
        cfg.get("person_gate.max_height_leg_ratio", 2.60)))
    coherent_min_trunk_leg = float(cfg.get(
        "person_gate.coherent_min_trunk_leg_ratio",
        cfg.get("person_gate.min_trunk_leg_ratio", 0.35)))
    coherent_max_trunk_leg = float(cfg.get(
        "person_gate.coherent_max_trunk_leg_ratio",
        cfg.get("person_gate.max_trunk_leg_ratio", 1.05)))
    coherent_max_ankle_sep = float(cfg.get(
        "person_gate.coherent_max_ankle_separation_leg", 1.50))
    failed_min_height_leg = float(cfg.get(
        "person_gate.failed_min_height_leg_ratio", 1.0))
    failed_max_height_leg = float(cfg.get(
        "person_gate.failed_max_height_leg_ratio", 3.2))
    failed_min_trunk_leg = float(cfg.get(
        "person_gate.failed_min_trunk_leg_ratio", 0.20))
    failed_max_trunk_leg = float(cfg.get(
        "person_gate.failed_max_trunk_leg_ratio", 1.25))
    failed_max_ankle_sep = float(cfg.get(
        "person_gate.failed_max_ankle_separation_leg",
        cfg.get("person_gate.max_ankle_separation_leg", 1.80)))
    max_height_iqr = float(cfg.get("person_gate.max_height_iqr_ratio", 0.65))
    max_leg_iqr = float(cfg.get("person_gate.max_leg_iqr_ratio", 0.45))
    impossible_order = float(cfg.get(
        "person_gate.impossible_order_frac", 0.25))
    impossible_height_leg = float(cfg.get(
        "person_gate.impossible_height_leg_ratio", 0.50))
    motion_min_ankle_iqr = float(cfg.get(
        "person_gate.motion_min_ankle_separation_iqr_leg", 0.04))
    motion_min_hip_travel = float(cfg.get(
        "person_gate.motion_min_hip_travel_leg_lengths", 0.30))
    motion_min_size_change = float(cfg.get(
        "person_gate.motion_min_size_change", 0.10))
    min_cycles_motion = int(cfg.get(
        "person_gate.min_cycles_for_motion_checks", 4))
    min_longest_detected = float(cfg.get(
        "person_gate.min_longest_detected_s_for_cycles", 0.80))
    max_event_disagreement = float(cfg.get(
        "person_gate.max_event_disagreement_frac", 0.40))
    max_jumps_coherent = int(cfg.get(
        "person_gate.max_identity_jumps_coherent", 3))

    failed: list[str] = []
    if detection_rate < min_detection:
        failed.append(f"a pose was found in only {detection_rate:.0%} of walking frames")
    if fully_visible < min_visible:
        failed.append(
            f"all gait joints were in frame in only {fully_visible:.0%} of walking frames"
        )
    if not np.isfinite(height_frac) or height_frac < min_height:
        if np.isfinite(height_frac):
            failed.append(
                f"the tracked body height was {height_frac:.0%} of frame height"
            )
        else:
            failed.append("the tracked body height could not be measured")
    if identity_jumps > max_jumps:
        failed.append(f"tracking jumped impossibly {identity_jumps} times")
    if camera_shake is not None and camera_shake > max_shake:
        failed.append(
            f"the background moved across {camera_shake:.0%} of frame width"
        )

    order_frac = float(out.get("person_order_frac", float("nan")))
    nose_order = float(out.get("person_nose_order_frac", float("nan")))
    height_leg = float(out.get("person_height_leg_ratio", float("nan")))
    trunk_leg = float(out.get("person_trunk_leg_ratio", float("nan")))
    ankle_p95 = float(out.get(
        "person_ankle_separation_p95_leg", float("nan")))
    ankle_iqr = float(out.get(
        "person_ankle_separation_iqr_leg", float("nan")))
    hip_travel = float(out.get(
        "person_hip_travel_leg_lengths", float("nan")))
    longest_detected = float(out.get(
        "person_longest_detected_s", float("nan")))
    anatomy_frames = int(out.get("person_anatomy_frames", 0) or 0)
    nose_frames = int(out.get("person_nose_frames", 0) or 0)
    anatomy_available = anatomy_frames >= min_anatomy_frames and np.isfinite(order_frac)

    anatomy_failed: list[str] = []
    if anatomy_available and order_frac < incoherent_order:
        anatomy_failed.append(
            "the shoulders, hips, knees and ankles were not in upright order "
            f"in {1 - order_frac:.0%} of tracked frames")
    if nose_frames >= min_anatomy_frames and np.isfinite(nose_order) \
            and nose_order < incoherent_order:
        anatomy_failed.append(
            f"the nose was above the shoulders in only {nose_order:.0%} "
            "of tracked frames")
    if np.isfinite(height_leg) and not failed_min_height_leg <= height_leg <= failed_max_height_leg:
        anatomy_failed.append(
            f"nose-to-ankle height was {height_leg:.2f} leg lengths")
    if np.isfinite(trunk_leg) and not failed_min_trunk_leg <= trunk_leg <= failed_max_trunk_leg:
        anatomy_failed.append(
            f"trunk length was {trunk_leg:.2f} leg lengths")
    if np.isfinite(ankle_p95) and ankle_p95 > failed_max_ankle_sep:
        anatomy_failed.append(
            f"the ankles separated by up to {ankle_p95:.1f} leg lengths")
    height_iqr = float(out.get("person_height_iqr_ratio", float("nan")))
    if np.isfinite(height_iqr) and height_iqr > max_height_iqr:
        anatomy_failed.append("the tracked body height changed implausibly")
    leg_iqr = float(out.get("person_leg_iqr_ratio", float("nan")))
    if np.isfinite(leg_iqr) and leg_iqr > max_leg_iqr:
        anatomy_failed.append("the tracked leg length changed implausibly")

    nose_coherent = (
        nose_frames < min_anatomy_frames or not np.isfinite(nose_order)
        or nose_order >= coherent_order)
    height_coherent = (
        not np.isfinite(height_leg)
        or coherent_min_height_leg <= height_leg <= coherent_max_height_leg)
    coherent_anatomy = bool(
        anatomy_available
        and order_frac >= coherent_order
        and nose_coherent
        and height_coherent
        and np.isfinite(trunk_leg)
        and coherent_min_trunk_leg <= trunk_leg <= coherent_max_trunk_leg
        and (not np.isfinite(ankle_p95) or ankle_p95 <= coherent_max_ankle_sep)
    )
    impossible_anatomy = bool(
        (np.isfinite(height_frac) and height_frac <= 0)
        or (anatomy_available and order_frac <= impossible_order)
        or (np.isfinite(height_leg) and height_leg <= impossible_height_leg)
    )

    summary = getattr(analysis, "cycle_summary", None) or {}
    valid_cycles = int(summary.get("n_valid", out.get("strides_valid", 0)) or 0)
    size_change = float(out.get("view_size_change", 0.0) or 0.0)
    walking_motion_absent = bool(
        valid_cycles > 0
        and np.isfinite(ankle_iqr) and ankle_iqr < motion_min_ankle_iqr
        and np.isfinite(hip_travel) and hip_travel < motion_min_hip_travel
        and size_change < motion_min_size_change
    )
    motion_failed: list[str] = []
    if walking_motion_absent:
        motion_failed.append(
            "the hips and ankles did not move like walking, despite gait "
            "cycles being reported")
    if valid_cycles >= min_cycles_motion and np.isfinite(longest_detected) \
            and longest_detected < min_longest_detected:
        motion_failed.append(
            f"the longest continuous pose track was {longest_detected:.1f}s")
    stride_time = getattr(
        getattr(analysis, "metrics", None), "stride_time_mean_s", None)
    event_agreement = getattr(analysis, "event_agreement_ms", None)
    if valid_cycles >= min_cycles_motion and stride_time and event_agreement \
            and event_agreement > max_event_disagreement * 1000 * float(stride_time):
        motion_failed.append(
            "two independent step-timing methods disagreed by "
            f"{event_agreement:.0f}ms")

    if impossible_anatomy or len(anatomy_failed) >= 2:
        reasons = anatomy_failed or [
            "the median tracked nose was at or below the ankles, which "
            "cannot be an upright walking person"]
        reasons.extend(motion_failed)
        reasons.extend(failed)
    elif coherent_anatomy:
        # A real but poor recording stays a poor recording.  It is not
        # relabelled as an empty room unless the tracker plainly switched
        # bodies repeatedly or reported cycles without walking motion.
        reasons = []
        if identity_jumps > max_jumps_coherent:
            reasons.append(
                f"tracking jumped impossibly {identity_jumps} times")
        reasons.extend(motion_failed)
        if not reasons:
            out["person_gate_failed_checks"] = failed
            out["person_gate_anatomy_failed_checks"] = anatomy_failed
            return None
    else:
        reasons = [*anatomy_failed, *motion_failed, *failed]
        if len(reasons) < min_failed:
            out["person_gate_failed_checks"] = failed
            out["person_gate_anatomy_failed_checks"] = anatomy_failed
            return None

    out["person_gate_failed_checks"] = failed
    out["person_gate_anatomy_failed_checks"] = anatomy_failed
    return Diagnostic(
        code="no_coherent_person",
        severity="blocker",
        title="No coherent walking person was found",
        detail=(
            "The pose tracker produced body-shaped landmarks, but they do not "
            "describe one coherent walking person: "
            + "; ".join(dict.fromkeys(reasons))
            + ". Any gait numbers from this clip would describe the tracking "
            "failure, not a walk, so they have been withheld."
        ),
        fix=(
            "Keep the camera fixed and record one person walking fully in "
            "frame. If the room was empty, discard the clip; motion alone is "
            "not a walk."
        ),
        measured={
            "detection_rate": detection_rate,
            "fully_visible_frac": fully_visible,
            "subject_height_frac": height_frac,
            "identity_jumps": identity_jumps,
            "camera_shake_frac": camera_shake,
            "failed_checks": failed,
            "anatomy_failed_checks": anatomy_failed,
            "motion_failed_checks": motion_failed,
            "impossible_anatomy": impossible_anatomy,
            "coherent_anatomy": coherent_anatomy,
            "order_frac": order_frac,
            "nose_order_frac": nose_order,
            "height_leg_ratio": height_leg,
            "trunk_leg_ratio": trunk_leg,
            "ankle_separation_p95_leg": ankle_p95,
            "longest_detected_s": longest_detected,
        },
    )


def _check_dropped_frames(extraction, analysis, series, raw, leg_px, cfg, out):
    """The camera skipped frames -- almost always because the scene was dim.

    The timing is already corrected for this (see pose/landmarker.py), so this
    is not a warning that the numbers are wrong. It is here because the cause
    is easy to fix at the next recording and the effect accumulates: every
    skipped frame is a sample filled in rather than measured, and stride-time
    variability is marked low-confidence above the configured share.
    """
    info = series.video
    rate = info.drop_rate_pct
    out["dropped_frames"] = info.dropped_frames
    out["drop_rate_pct"] = rate
    out["max_gap_frames"] = info.max_gap_frames
    if rate < float(cfg["timing_warn_drop_rate_pct"]):
        return None

    heavy = rate >= float(cfg["timing_lowconf_drop_rate_pct"])
    return Diagnostic(
        code="camera_dropped_frames",
        severity="major" if heavy else "minor",
        title="The camera skipped frames",
        detail=(
            f"The camera delivered no picture for {info.dropped_frames} frames "
            f"({rate:.0f}% of the recording). Phones do this when there is not "
            "enough light to expose each frame in time. Timing was rebuilt "
            "from the camera's own clock, so the measurements are not stretched "
            "or squashed, but the missing moments had to be filled in"
            + (", and step-to-step variability is marked as less reliable."
               if heavy else ".")
        ),
        fix=(
            "Record in brighter light: turn on the room lights or film in "
            "daylight. If the phone has a low-light or night mode for video, "
            "turn it off, since it lowers the frame rate on purpose."
        ),
        measured={"drop_rate_pct": rate, "dropped_frames": info.dropped_frames},
    )


def _check_frame_rate(extraction, analysis, series, raw, leg_px, cfg, out):
    """Frame rate, surfaced here so every recording problem is in one place."""
    fps = series.video.fps
    out["fps"] = fps
    target = float(cfg["target_fps"])
    if fps >= target:
        return None

    return Diagnostic(
        code="frame_rate_too_low",
        severity="minor",
        title="Frame rate is low for variability measurement",
        detail=(
            f"Recorded at {fps:g} fps, so gait events land on a "
            f"{1000 / fps:.0f}ms grid. Elderly stride-time variation is around "
            "25-35ms, so the grid is as coarse as the quantity being measured. "
            "Sub-frame interpolation recovers much of this, but not all."
        ),
        fix=(
            "Set the camera to 60 fps. On a phone this is in the video resolution "
            "settings, often labelled '1080p60'."
        ),
        measured={"fps": fps},
    )


# --------------------------------------------------------------------------
def _safe_div(numerator: float, denominator: float) -> float:
    if not denominator:
        return float("nan")
    return float(numerator) / float(denominator)
