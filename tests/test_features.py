"""Session feature extraction against synthetic ground truth."""
import numpy as np
import pytest

from gaitscreen.features.session import analyse
from fixtures.extraction import build_extraction
from fixtures.synthetic import EXPECTED_DOUBLE_SUPPORT_PCT

# --------------------------------------------------------------------------
# temporal metrics
# --------------------------------------------------------------------------
def test_cadence_matches_stride_time(cfg):
    """One stride is two steps -- these are derived independently and must agree."""
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16,
                                     stride_time_s=1.10, stride_time_cv=0.02)
    metrics = analyse(extraction, cfg).metrics

    assert metrics.cadence_spm is not None
    expected = 120.0 / metrics.stride_time_mean_s
    assert abs(metrics.cadence_spm - expected) / expected < 0.05


def test_cadence_recovered_from_ground_truth(cfg):
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16,
                                     stride_time_s=1.20, stride_time_cv=0.0)
    metrics = analyse(extraction, cfg).metrics
    assert abs(metrics.cadence_spm - 100.0) < 6.0  # 120 / 1.2


def test_double_support_recovered(cfg):
    """The fixture places toe-off at 60% of cycle, implying 20% double support."""
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16,
                                     stride_time_cv=0.0)
    metrics = analyse(extraction, cfg).metrics

    assert metrics.double_support_pct is not None
    assert abs(metrics.double_support_pct - EXPECTED_DOUBLE_SUPPORT_PCT) < 5.0


def test_variability_withheld_when_too_few_strides(cfg):
    """A CV from a handful of strides is sampling noise, not a measurement."""
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=4)
    metrics = analyse(extraction, cfg).metrics

    assert metrics.stride_time_cv_pct is None
    assert "at least" in metrics.unavailable["stride_time_cv_pct"]
    # The underlying numbers are still reported, just not the derived CV.
    assert metrics.stride_time_mean_s is not None


def test_variability_marked_low_confidence_at_low_frame_rate(cfg):
    extraction, _ = build_extraction(cfg, fps=25.0, n_strides=20)
    metrics = analyse(extraction, cfg).metrics

    assert metrics.stride_time_cv_pct is not None
    assert "25 fps" in metrics.low_confidence_metrics["stride_time_cv_pct"]


def test_variability_not_flagged_at_high_frame_rate(cfg):
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=20)
    metrics = analyse(extraction, cfg).metrics
    assert "stride_time_cv_pct" not in metrics.low_confidence_metrics


# --------------------------------------------------------------------------
# spatial metrics
# --------------------------------------------------------------------------
def test_symmetric_walker_reads_as_symmetric(cfg):
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16,
                                     stride_time_cv=0.0)
    metrics = analyse(extraction, cfg).metrics

    assert metrics.step_length_asymmetry_pct is not None
    assert metrics.step_length_asymmetry_pct < 10.0
    assert metrics.step_time_asymmetry_pct < 10.0


def test_gait_speed_recovered_with_calibration(cfg):
    extraction, truth = build_extraction(
        cfg, calibrate=True, fps=60.0, n_strides=16, speed_px_s=180.0,
        scale_m_per_px=0.005, width=1280,
    )
    metrics = analyse(extraction, cfg).metrics

    assert metrics.gait_speed_mps is not None
    assert abs(metrics.gait_speed_mps - truth.speed_m_s) < 0.1 * truth.speed_m_s


def test_gait_speed_refused_without_calibration(cfg):
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16, speed_px_s=180.0)
    metrics = analyse(extraction, cfg).metrics

    assert metrics.gait_speed_mps is None
    assert "no calibration" in metrics.unavailable["gait_speed_mps"]
    # Timing metrics must be unaffected by a missing calibration.
    assert metrics.cadence_spm is not None


def test_gait_speed_refused_for_in_place_walk(cfg):
    extraction, _ = build_extraction(cfg, calibrate=True, fps=60.0, n_strides=16,
                                     in_place=True)
    metrics = analyse(extraction, cfg).metrics

    assert metrics.gait_speed_mps is None
    assert "forward travel" in metrics.unavailable["gait_speed_mps"]
    assert metrics.stride_time_cv_pct is not None, (
        "an unmeasurable speed must not suppress the calibration-free metrics"
    )


def test_trunk_sway_reports_the_sagittal_substitute(cfg):
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16)
    result = analyse(extraction, cfg)

    assert result.metrics.trunk_ap_sway_norm is not None
    note = result.metrics.low_confidence_metrics["trunk_ap_sway_norm"]
    assert "lateral trunk sway cannot be measured" in note


# --------------------------------------------------------------------------
# joint angles
# --------------------------------------------------------------------------
def test_angle_curves_produced_for_every_joint(cfg):
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16)
    angles = analyse(extraction, cfg).angles

    assert angles.percent.shape == (101,)
    for side in ("left", "right"):
        for joint in ("hip", "knee", "ankle"):
            rows = angles.curves[f"{side}_{joint}"]
            assert rows.shape[1] == 101
            assert rows.shape[0] >= 5


def test_knee_flexes_during_swing(cfg):
    """Sign convention check: knee flexion must be positive in swing."""
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16)
    angles = analyse(extraction, cfg).angles

    knee = angles.mean_curve("left_knee")
    swing_peak = float(np.nanmax(knee[60:90]))
    stance_min = float(np.nanmin(knee[0:40]))
    assert swing_peak > stance_min
    assert swing_peak > 20.0, "swing-phase knee flexion should be clearly positive"


# --------------------------------------------------------------------------
# self-consistency guards
# --------------------------------------------------------------------------
def test_clean_walk_raises_no_consistency_warnings(cfg):
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16,
                                     stride_time_cv=0.02)
    notes = " ".join(analyse(extraction, cfg).notes)

    assert "inconsistent" not in notes
    assert "told apart" not in notes
    assert "independent count" not in notes


def test_swapped_limb_labels_are_detected(cfg):
    """MediaPipe can swap left and right on low-texture subjects.

    Undetected, this halves stride time and inflates asymmetry while every
    number still looks individually plausible.
    """
    from gaitscreen.pose.schema import SIDE_LANDMARKS

    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16,
                                     stride_time_cv=0.0)
    series = extraction.series
    # Make the "right" limb a copy of the left: the legs no longer alternate.
    for joint in ("hip", "knee", "ankle", "heel", "foot_index"):
        series.xy[:, int(SIDE_LANDMARKS["right"][joint])] = series.xy[
            :, int(SIDE_LANDMARKS["left"][joint])
        ]

    result = analyse(extraction, cfg)
    notes = " ".join(result.notes)
    assert "not being tracked separately" in notes, (
        f"limb duplication went undetected; notes were: {result.notes}"
    )
    # The affected metrics must not be reported as if they were sound: either
    # withheld outright, or carried with the caveat attached.
    metrics = result.metrics
    for metric in ("double_support_pct", "step_length_asymmetry_pct"):
        assert (
            metrics.value(metric) is None
            or metric in metrics.low_confidence_metrics
        ), f"{metric} was reported without qualification"


def test_no_passes_marks_everything_unavailable(cfg):
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16)
    extraction.segments = []

    result = analyse(extraction, cfg)
    assert result.metrics.n_passes == 0
    assert result.metrics.cadence_spm is None
    assert all(
        reason for reason in result.metrics.unavailable.values()
    ), "every unavailable metric needs a stated reason"


# --------------------------------------------------------------------------
# steps never span a turn or a stop
# --------------------------------------------------------------------------
def _two_passes(gap_s, step_s=0.5, strikes_per_pass=8):
    """Heel strikes, alternating sides, in two passes ``gap_s`` apart."""
    from gaitscreen.types import GaitCycle, GaitEvent

    events, cycles = [], []
    for index, start in enumerate((1.0, 1.0 + strikes_per_pass * step_s + gap_s)):
        times = [start + k * step_s for k in range(strikes_per_pass)]
        sides = ["left", "right"] * (strikes_per_pass // 2)
        events += [GaitEvent(t=t, kind="heel_strike", side=s, frame=0)
                   for t, s in zip(times, sides)]
        # One valid cycle per pass covering all its strikes.
        cycles.append(GaitCycle(side="left", t_start=times[0], t_end=times[-1],
                                start_frame=0, end_frame=0, pass_index=index))
    return events, cycles


def _step_measures(cfg, events, cycles):
    from gaitscreen.features.spatiotemporal import step_measures

    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=4)
    return step_measures(extraction.series, events, cycles, [])


def test_a_turn_is_never_counted_as_a_step(cfg):
    """The gap between passes is a turn or a stop, not a step.

    Pooling strikes across passes put that 4-7 s gap into one side's mean
    step time. On the garage pilot walks it reported step-time asymmetry of
    22-99% for healthy walkers whose steps differ by 0.5-3%.
    """
    events, cycles = _two_passes(gap_s=5.0)
    measures = _step_measures(cfg, events, cycles)

    times = measures.all_step_times()
    assert times.size == 14  # 7 steps in each pass, none across the gap
    np.testing.assert_allclose(times, 0.5)


def test_a_short_stop_is_not_a_step_either(cfg):
    """A gap under the cadence guard's 1.8x cut-off would still leak through
    if grouping by pass were left to the guard."""
    events, cycles = _two_passes(gap_s=0.3)
    times = _step_measures(cfg, events, cycles).all_step_times()
    np.testing.assert_allclose(times, 0.5)


def test_a_mistimed_strike_inside_a_pass_is_dropped(cfg):
    """A wildly long interval within a pass is a missed or late event."""
    events, cycles = _two_passes(gap_s=5.0)
    events[3].t += 0.45  # a late strike: one 0.95 s step, then a 0.05 s one
    times = _step_measures(cfg, events, cycles).all_step_times()
    assert np.all((times > 0.25) & (times < 0.9))


def test_step_time_asymmetry_is_symmetric_across_passes(cfg):
    """End to end: a symmetric walk filmed in several passes stays symmetric."""
    extraction, _ = build_extraction(cfg, fps=60.0, n_strides=16,
                                     stride_time_cv=0.0)
    metrics = analyse(extraction, cfg).metrics
    assert metrics.step_time_asymmetry_pct is not None
    assert metrics.step_time_asymmetry_pct < 5.0



def test_adjacent_segments_with_no_gap_are_merged(cfg):
    """Segments with no gap between them are one continuous walk."""
    extraction, _ = build_extraction(
        cfg, fps=60.0, n_strides=16, stride_time_cv=0.0, in_place=True)
    midpoint = extraction.series.n_frames // 2
    extraction.segments = [(0, midpoint), (midpoint, extraction.series.n_frames)]
    result = analyse(extraction, cfg)
    assert result.selected_segments == []
    assert result.discarded_segments == 0


def test_segment_groups_split_different_body_proportions(cfg):
    from gaitscreen.features.session import _segment_groups
    segments = [(0, 300), (600, 900)]
    signatures = [
        {"body": {"torso_to_leg": 0.80, "thigh_to_shank": 1.00,
                  "upper_arm_to_forearm": 0.90, "head_to_torso": 0.35}},
        {"body": {"torso_to_leg": 0.65, "thigh_to_shank": 1.25,
                  "upper_arm_to_forearm": 1.15, "head_to_torso": 0.50}},
    ]
    assert _segment_groups(segments, signatures, 60.0, cfg) == [[0], [1]]
    # Very different bodies stay separate even with a brief gap.
    assert _segment_groups(
        [(0, 300), (330, 630)], signatures, 60.0, cfg) == [[0], [1]]
    # Same body with a brief occlusion gap merges.
    assert _segment_groups(
        [(0, 300), (330, 630)], [signatures[0], signatures[0]],
        60.0, cfg) == [[0, 1]]
    # Similar bodies after a long gap stay separate.
    similar = {"body": {"torso_to_leg": 0.81, "thigh_to_shank": 1.01,
                        "upper_arm_to_forearm": 0.91,
                        "head_to_torso": 0.36}}
    assert _segment_groups(
        [(0, 300), (900, 1200)], [signatures[0], similar],
        60.0, cfg) == [[0], [1]]


def test_second_segment_selected_remaps_pass_index(cfg):
    """Strides must point at the renumbered pass list, not the old one."""
    extraction, _ = build_extraction(
        cfg, fps=60.0, n_strides=16, stride_time_cv=0.0, in_place=True)
    n = extraction.series.n_frames
    extraction.segments = [(0, 10), (200, n)]
    result = analyse(extraction, cfg)
    assert result.selected_segments == [(200, n)]
    assert result.discarded_segments == 1
    assert result.cycles
    assert all(0 <= cycle.pass_index < len(result.passes)
               for cycle in result.cycles)
