"""Recording diagnostics.

Each test degrades one property of an otherwise-clean synthetic recording and
checks that the diagnostic layer names *that* problem — not merely that
something went wrong. A diagnostic that fires on everything is as useless as one
that never fires, so the clean-recording case is checked just as carefully.
"""
import numpy as np
import pytest

from gaitscreen.features.session import analyse
from gaitscreen.io.video import CameraMotion
from gaitscreen.pose.schema import PL, SIDE_LANDMARKS
from gaitscreen.pipeline import analyse_extraction
from gaitscreen.quality.diagnostics import (
    _check_coherent_person, _longest_detected_run_s, diagnose)
from gaitscreen.reporting.plain import summarise
from gaitscreen.types import CORE_METRICS
from fixtures.extraction import build_extraction


def _report(cfg, **kwargs):
    extraction, _ = build_extraction(cfg, **kwargs)
    return diagnose(extraction, analyse(extraction, cfg), cfg), extraction


def _clean(cfg, **overrides):
    """A recording with nothing wrong with it: big subject, 60 fps, many strides.

    ``in_place=True`` is not a shortcut. At a good framing -- subject filling
    half the frame, so a leg is ~340 px -- one stride covers roughly 480 px, and
    sixteen of them is 7600 px. That cannot fit inside a 1280 px frame, so a
    single overground pass at good framing physically cannot contain enough
    strides for a variability measurement. Real recordings solve this with
    several passes back and forth; the fixture stands in for that by keeping the
    subject in place. The diagnostics here are about framing, angle, clothing and
    tracking, none of which depend on net translation.
    """
    params = dict(fps=60.0, n_strides=16, leg_length_px=340, width=1280,
                  height=720, stride_time_cv=0.02, in_place=True)
    params.update(overrides)
    return params


# --------------------------------------------------------------------------
# the clean case
# --------------------------------------------------------------------------
def test_good_recording_reports_no_problems(cfg):
    report, _ = _report(cfg, **_clean(cfg))
    assert report.is_clean, (
        "a well-framed 60 fps recording of a long walk must produce no "
        f"diagnostics, got: {report.codes()}"
    )
    assert report.headline is None


def test_measurements_are_always_reported(cfg):
    """Even a clean recording exposes its numbers, for tuning a setup."""
    report, _ = _report(cfg, **_clean(cfg))
    for key in ("subject_height_frac", "leg_length_px", "fully_visible_frac",
                "camera_angle_deg", "foot_jitter_norm", "strides_valid", "fps"):
        assert key in report.measurements, f"{key} missing from measurements"


# --------------------------------------------------------------------------
# framing and subject size
# --------------------------------------------------------------------------
def test_small_subject_is_flagged_with_a_distance_factor(cfg):
    report, _ = _report(cfg, **_clean(cfg, leg_length_px=60, height=720))
    codes = report.codes()

    assert "subject_too_small" in codes
    diagnostic = next(d for d in report.diagnostics if d.code == "subject_too_small")
    assert "x closer" in diagnostic.fix, "the fix must say how much closer"
    assert diagnostic.measured["subject_height_frac"] < 0.45


def test_subject_leaving_frame_is_flagged(cfg):
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    # Blank the lower body for the first half: the subject is only partly in shot.
    half = extraction.series.n_frames // 2
    for side in ("left", "right"):
        for joint in ("ankle", "heel", "foot_index"):
            extraction.series.xy[:half, int(SIDE_LANDMARKS[side][joint])] = np.nan

    report = diagnose(extraction, analyse(extraction, cfg), cfg)
    assert "subject_not_in_frame" in report.codes()
    diagnostic = next(d for d in report.diagnostics
                      if d.code == "subject_not_in_frame")
    assert "usable_seconds" in diagnostic.measured


def test_subject_alternating_visibility_is_flagged(cfg):
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    for side in ("left", "right"):
        for joint in ("ankle", "heel", "foot_index"):
            extraction.series.xy[::2, int(SIDE_LANDMARKS[side][joint])] = np.nan
    report = diagnose(extraction, analyse(extraction, cfg), cfg)
    assert "subject_not_in_frame" in report.codes()


def test_feet_below_frame_edge_are_flagged(cfg):
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    feet = [int(SIDE_LANDMARKS[s][j]) for s in ("left", "right")
            for j in ("heel", "foot_index")]
    # Push the feet to the very bottom of the frame (y-up, so near zero).
    extraction.series.xy[:, feet, 1] = 1.0

    report = diagnose(extraction, analyse(extraction, cfg), cfg)
    assert "feet_clipped" in report.codes()


# --------------------------------------------------------------------------
# camera angle
# --------------------------------------------------------------------------
def test_side_on_recording_reads_near_zero_degrees(cfg):
    report, _ = _report(cfg, **_clean(cfg))
    assert report.measurements["camera_angle_deg"] < 10.0


def test_oblique_camera_angle_is_flagged(cfg):
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    series = extraction.series
    # Separate the shoulders horizontally, as a front-quarter view would.
    trunk = float(np.nanmedian(
        series.point(PL.LEFT_SHOULDER)[:, 1] - series.point(PL.LEFT_HIP)[:, 1]
    ))
    # Both shoulders move, so each takes half the intended separation.
    # A separation of 0.7 x the anatomical width implies asin(0.7) = 44 degrees.
    offset = 0.5 * 0.7 * 0.79 * trunk
    series.xy[:, int(PL.LEFT_SHOULDER), 0] += offset
    series.xy[:, int(PL.RIGHT_SHOULDER), 0] -= offset

    report = diagnose(extraction, analyse(extraction, cfg), cfg)
    assert "oblique_camera_angle" in report.codes()
    diagnostic = next(d for d in report.diagnostics
                      if d.code == "oblique_camera_angle")
    assert 38 < diagnostic.measured["camera_angle_deg"] < 52
    assert diagnostic.measured["foreshortening"] > 0.1


# --------------------------------------------------------------------------
# clothing and tracking quality
# --------------------------------------------------------------------------
def test_loose_clothing_signature_is_flagged(cfg):
    """Low leg visibility against a confidently-tracked torso."""
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    lower = [int(SIDE_LANDMARKS[s][j]) for s in ("left", "right")
             for j in ("knee", "ankle", "heel", "foot_index")]
    extraction.raw.visibility[:, lower] = 0.55

    report = diagnose(extraction, analyse(extraction, cfg), cfg)
    assert "lower_body_occluded" in report.codes()
    diagnostic = next(d for d in report.diagnostics
                      if d.code == "lower_body_occluded")
    assert "clothing" in diagnostic.detail
    assert "trousers" in diagnostic.fix


def test_clothing_check_does_not_fire_on_uniform_visibility(cfg):
    """A dim recording that is *equally* dim everywhere is not a clothing problem."""
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    extraction.raw.visibility[:, :] = 0.6

    report = diagnose(extraction, analyse(extraction, cfg), cfg)
    assert "lower_body_occluded" not in report.codes()


def test_jittery_foot_tracking_is_flagged(cfg):
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    rng = np.random.default_rng(3)
    for side in ("left", "right"):
        index = int(SIDE_LANDMARKS[side]["heel"])
        extraction.series.xy[:, index, 0] += rng.normal(
            0, 0.05 * 340, extraction.series.n_frames
        )

    report = diagnose(extraction, analyse(extraction, cfg), cfg)
    assert "noisy_foot_tracking" in report.codes()


def test_person_switch_is_flagged(cfg):
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    # Teleport the whole body mid-recording, as a tracker swapping subjects would.
    half = extraction.series.n_frames // 2
    extraction.series.xy[half:, :, 0] += 400.0

    report = diagnose(extraction, analyse(extraction, cfg), cfg)
    assert "tracking_switched_person" in report.codes()
    diagnostic = next(d for d in report.diagnostics
                      if d.code == "tracking_switched_person")
    assert diagnostic.measured["identity_jumps"] >= 1


def test_camera_shake_is_flagged_but_a_steady_pan_is_not(cfg):
    shaky = CameraMotion(net_px=2.0, path_px=400.0, determinate=True, n_samples=50)
    report, _ = _report(cfg, camera=shaky, **_clean(cfg))
    assert "camera_shake" in report.codes()

    # A steady pan has path ~= net: it is a different problem, handled by the
    # speed feasibility check, and must not be reported as shake.
    panning = CameraMotion(net_px=400.0, path_px=402.0, determinate=True, n_samples=50)
    report, _ = _report(cfg, camera=panning, **_clean(cfg))
    assert "camera_shake" not in report.codes()


# --------------------------------------------------------------------------
# walk length and frame rate
# --------------------------------------------------------------------------
def test_short_walk_says_how_much_more_is_needed(cfg):
    report, _ = _report(cfg, **_clean(cfg, n_strides=4))
    assert "walk_too_short" in report.codes()
    diagnostic = next(d for d in report.diagnostics if d.code == "walk_too_short")
    assert "more walking" in diagnostic.fix or "longer walk" in diagnostic.fix
    assert diagnostic.measured["strides_needed"] == 10


def test_low_frame_rate_is_minor_not_blocking(cfg):
    report, _ = _report(cfg, **_clean(cfg, fps=30.0))
    codes = report.codes()
    assert "frame_rate_too_low" in codes
    diagnostic = next(d for d in report.diagnostics if d.code == "frame_rate_too_low")
    assert diagnostic.severity == "minor", (
        "a low frame rate degrades one metric; it does not stop the measurement"
    )


def test_impossible_anatomy_is_no_coherent_person(cfg):
    """An empty-room hallucination can put the nose below the ankles."""
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    extraction.subject_px_height = -53.0

    report = diagnose(extraction, analyse(extraction, cfg), cfg)

    assert report.no_coherent_person
    diagnostic = next(d for d in report.diagnostics
                      if d.code == "no_coherent_person")
    assert diagnostic.severity == "blocker"
    assert diagnostic.measured["impossible_anatomy"] is True
    assert "nose was at or below the ankles" in diagnostic.detail


def test_person_gate_needs_three_independent_failures(cfg):
    """One or two weak signals can still be a real, imperfect recording."""
    section = cfg.section("diagnostics")
    base = {
        "detection_rate": 0.39,
        "fully_visible_frac": 0.42,
        "subject_height_frac": 0.50,
        "identity_jumps": 0,
        "camera_shake_frac": 0.0,
    }
    assert _check_coherent_person(None, None, None, None, None,
                                  section, dict(base)) is None

    empty_room = {
        **base,
        "subject_height_frac": -0.07,
        "identity_jumps": 2,
        "camera_shake_frac": 0.25,
    }
    diagnostic = _check_coherent_person(None, None, None, None, None,
                                        section, dict(empty_room))
    assert diagnostic is not None
    assert diagnostic.code == "no_coherent_person"
    assert len(diagnostic.measured["failed_checks"]) == 5


def test_no_coherent_person_withholds_all_gait_results(cfg):
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    extraction.subject_px_height = -53.0

    result = analyse_extraction(extraction, cfg, user_id="u")
    summary = summarise(result, cfg)

    assert result.diagnostics.no_coherent_person
    assert all(result.metrics.value(metric) is None for metric in CORE_METRICS)
    assert result.metrics.cadence_spm is None
    assert result.metrics.n_strides_valid == 0
    assert result.analysis.cycle_summary["n_valid"] == 0
    assert result.analysis.events == []
    assert result.analysis.cycles == []
    assert result.quality.score == 0.0
    assert result.quality.low_confidence
    assert all(flag.trigger == "quality" for flag in result.flags.flags)
    assert summary.tone == "insufficient"
    assert summary.headline == "This video could not be measured"
    assert summary.n_measured == 0


# --------------------------------------------------------------------------
# report structure
# --------------------------------------------------------------------------
def test_diagnostics_are_ordered_most_severe_first(cfg):
    report, _ = _report(cfg, **_clean(cfg, leg_length_px=50, n_strides=3, fps=25.0))
    ranks = [d.rank for d in report.diagnostics]
    assert ranks == sorted(ranks)
    assert report.headline is report.diagnostics[0]


def test_every_diagnostic_is_actionable(cfg):
    """A diagnostic without a concrete fix is just a restated failure."""
    report, _ = _report(cfg, **_clean(cfg, leg_length_px=50, n_strides=3, fps=25.0))
    assert report.diagnostics
    for diagnostic in report.diagnostics:
        assert diagnostic.title and not diagnostic.title.endswith("."), diagnostic.code
        assert len(diagnostic.detail) > 40, diagnostic.code
        assert len(diagnostic.fix) > 25, diagnostic.code
        assert diagnostic.measured, diagnostic.code
        # The fix must tell someone what to do, not restate the measurement.
        assert any(
            verb in diagnostic.fix.lower()
            for verb in ("record", "set ", "place", "stand", "tilt", "put",
                         "capture", "fill", "start", "make sure")
        ), f"{diagnostic.code} fix is not an instruction: {diagnostic.fix}"


def test_blockers_are_separable_from_advice(cfg):
    report, _ = _report(cfg, **_clean(cfg, leg_length_px=50, n_strides=3))
    assert report.blockers
    assert all(d.severity == "blocker" for d in report.blockers)


def _person_gate_measurements(**overrides):
    measurements = {
        "detection_rate": 0.95,
        "fully_visible_frac": 0.95,
        "subject_height_frac": 0.55,
        "identity_jumps": 0,
        "camera_shake_frac": 0.0,
        "person_anatomy_frames": 300,
        "person_nose_frames": 300,
        "person_order_frac": 0.98,
        "person_nose_order_frac": 0.99,
        "person_height_leg_ratio": 1.94,
        "person_trunk_leg_ratio": 0.74,
        "person_height_iqr_ratio": 0.04,
        "person_leg_iqr_ratio": 0.08,
        "person_ankle_separation_iqr_leg": 0.35,
        "person_ankle_separation_p95_leg": 0.75,
        "person_hip_travel_leg_lengths": 5.0,
        "person_longest_detected_s": 5.0,
    }
    measurements.update(overrides)
    return measurements


def test_coherent_anatomy_rescues_poor_real_recording(cfg):
    """Late entry, occlusion and shake do not make a real person furniture."""
    section = cfg.section("diagnostics")
    measurements = _person_gate_measurements(
        detection_rate=0.15,
        fully_visible_frac=0.04,
        subject_height_frac=0.30,
        identity_jumps=1,
        camera_shake_frac=0.20,
        person_longest_detected_s=0.46,
    )
    assert _check_coherent_person(
        None, None, None, None, None, section, measurements) is None


def test_clean_static_hallucination_is_rejected_by_anatomy(cfg):
    """A still empty room can have clean detection and no camera shake."""
    section = cfg.section("diagnostics")
    measurements = _person_gate_measurements(
        detection_rate=0.90,
        fully_visible_frac=0.90,
        subject_height_frac=-0.05,
        person_order_frac=0.0,
        person_nose_order_frac=0.15,
        person_height_leg_ratio=-0.33,
        person_ankle_separation_p95_leg=1.72,
        person_hip_travel_leg_lengths=0.09,
        person_longest_detected_s=0.30,
    )
    diagnostic = _check_coherent_person(
        None, None, None, None, None, section, measurements)
    assert diagnostic is not None
    assert diagnostic.code == "no_coherent_person"
    assert len(diagnostic.measured["anatomy_failed_checks"]) >= 2


def test_ambiguous_anatomy_needs_independent_failures(cfg):
    """Seated or pet-like proportions are not rejected on one signal."""
    section = cfg.section("diagnostics")
    ambiguous = _person_gate_measurements(
        person_order_frac=0.40,
        person_height_leg_ratio=1.10,
    )
    assert _check_coherent_person(
        None, None, None, None, None, section, dict(ambiguous)) is None

    poor = {
        **ambiguous,
        "detection_rate": 0.30,
        "fully_visible_frac": 0.30,
    }
    diagnostic = _check_coherent_person(
        None, None, None, None, None, section, poor)
    assert diagnostic is not None
    assert diagnostic.code == "no_coherent_person"


def test_coherent_anatomy_with_repeated_switching_is_rejected(cfg):
    section = cfg.section("diagnostics")
    measurements = _person_gate_measurements(identity_jumps=5)
    diagnostic = _check_coherent_person(
        None, None, None, None, None, section, measurements)
    assert diagnostic is not None
    assert "tracking jumped" in diagnostic.detail


def test_reported_cycles_without_walking_motion_are_rejected(cfg):
    from types import SimpleNamespace

    section = cfg.section("diagnostics")
    analysis = SimpleNamespace(
        cycle_summary={"n_valid": 6},
        metrics=SimpleNamespace(stride_time_mean_s=1.0),
        event_agreement_ms=20.0,
    )
    measurements = _person_gate_measurements(
        person_ankle_separation_iqr_leg=0.01,
        person_hip_travel_leg_lengths=0.10,
    )
    diagnostic = _check_coherent_person(
        None, analysis, None, None, None, section, measurements)
    assert diagnostic is not None
    assert "did not move like walking" in diagnostic.detail


def test_lower_visibility_retry_recovers_real_strides(cfg):
    """Real ankles below 0.5 visibility should not read as no steps at all."""
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    lower = [int(SIDE_LANDMARKS[s][j]) for s in ("left", "right")
             for j in ("knee", "ankle", "heel", "foot_index")]
    extraction.raw.visibility[:, lower] = 0.4
    extraction.series.xy[:, lower] = np.nan
    extraction.segments = []

    result = analyse_extraction(extraction, cfg, user_id="u")

    assert result.metrics.n_strides_valid > 0
    assert not result.diagnostics.no_coherent_person
    assert result.quality.low_confidence
    assert result.quality.low_confidence_reason == "visibility_retry"
    assert result.quality.components["visibility_retry"] == 0.0
    assert any("excluded from personal baseline" in note
               for note in result.quality.notes)
    assert any("trend-only" in caveat
               for caveat in result.metrics.low_confidence_metrics.values())
    assert any(flag.code == "low_data_quality"
               and "lower landmark-visibility" in flag.message
               for flag in result.flags.flags)
    assert any("retried at 0.3" in note for note in result.notes)


def test_person_gate_thresholds_come_from_config(cfg):
    """Changing a failed-band limit in config changes the gate decision."""
    measurements = _person_gate_measurements(
        person_order_frac=0.40,
        person_height_leg_ratio=1.10,
        detection_rate=0.30,
        fully_visible_frac=0.30,
    )
    section = cfg.section("diagnostics")
    assert _check_coherent_person(
        None, None, None, None, None, section, dict(measurements)) is not None

    relaxed = cfg.with_overrides({
        "diagnostics": {"person_gate": {"incoherent_order_frac": 0.30}}
    }).section("diagnostics")
    assert _check_coherent_person(
        None, None, None, None, None, relaxed, dict(measurements)) is None


def test_empty_tail_does_not_dilute_detection_rate(cfg):
    extraction, _ = build_extraction(cfg, **_clean(cfg))
    analysis = analyse(extraction, cfg)
    # Simulate motion-trigger tail: no pose after the walk.
    extraction.raw.detected[:] = False
    n = len(extraction.raw.detected)
    extraction.raw.detected[int(n * 0.3):int(n * 0.7)] = True
    analysis.passes = []
    extraction.segments = []
    report = diagnose(extraction, analysis, cfg)
    assert report.measurements["clip_detection_rate"] < 0.5
    assert report.measurements["detection_rate"] > 0.95
    assert not report.no_coherent_person


def test_longest_detected_run_tolerates_dropped_frames():
    """Dropping every third frame must not reset a real pose track."""
    detected = np.ones(180, dtype=bool)
    detected[2::3] = False
    assert _longest_detected_run_s(detected, fps=30.0) > 5.9


def test_longest_detected_run_rejects_sparse_detections():
    """Isolated detections cannot bridge into a fake long track."""
    detected = np.zeros(180, dtype=bool)
    detected[::4] = True
    assert _longest_detected_run_s(detected, fps=30.0) < 0.1


def test_longest_detected_run_dense_then_sparse_not_worse_than_strict():
    """A solid first second still counts if tracking later becomes sparse."""
    detected = np.zeros(180, dtype=bool)
    detected[:31] = True
    detected[31::3] = True
    assert _longest_detected_run_s(detected, fps=30.0) >= 1.0


def test_longest_detected_run_camera_gaps_do_not_break_track():
    """Camera-dropped rows are not pose misses."""
    detected = np.ones(180, dtype=bool)
    observed = np.ones(180, dtype=bool)
    observed[2::3] = False
    detected[~observed] = False
    assert _longest_detected_run_s(
        detected, fps=30.0, observed=observed) > 5.9


def test_longest_detected_run_long_pose_miss_breaks_track():
    """A long missed-pose stretch on delivered frames is real evidence."""
    detected = np.ones(180, dtype=bool)
    observed = np.ones(180, dtype=bool)
    detected[90:105] = False
    assert _longest_detected_run_s(
        detected, fps=30.0, observed=observed) == pytest.approx(3.0)


def test_longest_detected_run_tolerates_single_frame_blinks():
    """Ordinary MediaPipe blinks must not reject a real walk."""
    detected = np.ones(360, dtype=bool)
    observed = np.ones(360, dtype=bool)
    detected[25::25] = False
    assert _longest_detected_run_s(
        detected, fps=60.0, observed=observed) > 5.0
