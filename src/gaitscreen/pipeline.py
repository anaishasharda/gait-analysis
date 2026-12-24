"""Pipeline stages, composed end to end.

Stage 1 -- :func:`extract_session`: ingestion, calibration validation, landmark
extraction, smoothing, and an explicit account of what the resulting
trajectories can and cannot support.

Stage 2 -- :func:`analyse_video`: segmentation, feature extraction, quality
scoring and flagging, producing a complete :class:`SessionResult`.

Stage 3 -- :func:`persist_session`: writes the result to the database and the
per-session artifact directory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as date_type
from pathlib import Path
from typing import Optional

import pandas as pd

from .calibration.lens import LensModel
from .calibration.model import Calibration
from .calibration.verify import CalibrationCheck
from .calibration import verify as calibration_verify
from .config import Config
from .features.session import SessionAnalysis, analyse
from .flagging.engine import FlagResult, evaluate as evaluate_flags
from .io import video as video_io
from .io.video import CameraMotion
from .pose import landmarker
from .pose.to_pixels import subject_pixel_height, to_pixels
from .signal import filters, resample
from .quality import feasibility
from .quality import view as view_module
from .quality.view import ViewClassification
from .quality.diagnostics import RecordingReport, diagnose
from .quality.score import score_session
from .storage.artifacts import SessionArtifacts
from .storage.repository import SessionRecord, SessionRepository, make_session_id
from .types import (CORE_METRICS, PixelSeries, QualityReport, RawLandmarks,
                    SpeedFeasibility, VideoInfo)
from .version import ALGO_VERSION
from .walk_zone import public_report as walk_zone_public_report


@dataclass
class Extraction:
    """Everything stage 1 produces for one video."""

    info: VideoInfo
    raw: RawLandmarks
    series: PixelSeries  # filtered, gap-filled, isotropic pixels, y-up
    segments: list[tuple[int, int]]
    camera_motion: CameraMotion
    speed: SpeedFeasibility
    calibration: Optional[Calibration]
    calibration_check: CalibrationCheck
    gap_summary: dict[str, int]
    subject_px_height: float
    view: Optional[ViewClassification] = None
    # Lens model the landmarks were corrected with, if any. ``raw`` stays as
    # the camera saw it (and as archived); ``series`` is corrected.
    lens: Optional["LensModel"] = None
    floor_setup: object = None
    camera_view: dict = field(default_factory=dict)

    @property
    def warnings(self) -> list[str]:
        """All ingestion-level caveats, in the order a user should read them."""
        out = list(self.info.warnings)
        if self.speed.reason:
            out.append(self.speed.reason)
        if self.calibration_check.reason:
            out.append(self.calibration_check.reason)
        if self.camera_motion.note:
            out.append(self.camera_motion.note)
        if not self.segments:
            out.append(
                "no analysis segment long enough to contain a full gait cycle was "
                "found; landmark tracking may be failing"
            )
        return out

    @property
    def usable_frames(self) -> int:
        return sum(stop - start for start, stop in self.segments)


def extract_session(
    video_path: str | Path,
    cfg: Config,
    *,
    calibration: Optional[Calibration] = None,
    project_root: str | Path = ".",
    progress: Optional[callable] = None,
    check_camera_motion: bool = True,
    lens: Optional["LensModel"] = None,
    floor_setup=None,
    camera_view: Optional[dict] = None,
) -> Extraction:
    """Run stage 1 over one video file.

    Order matters here. Pose extraction comes before camera-motion estimation
    because the subject's bounding box is needed to mask the subject out of the
    background feature tracking -- otherwise the subject's own limbs dominate the
    flow field and every recording looks like a moving camera.
    """
    info = video_io.probe(video_path, cfg)
    raw = landmarker.extract(info, cfg, project_root=project_root, progress=progress)

    if check_camera_motion:
        motion = video_io.estimate_camera_motion(
            info.path, cfg, landmarker.subject_boxes(raw),
            max_frames=int(cfg.get("video.max_frames", 0) or 0),
        )
    else:
        motion = CameraMotion(
            net_px=0.0, path_px=0.0, determinate=False, n_samples=0,
            note="camera-motion check skipped",
        )

    return extraction_from_raw(
        raw, cfg, motion=motion, calibration=calibration, lens=lens,
        floor_setup=floor_setup, camera_view=camera_view)


def extraction_from_raw(
    raw: RawLandmarks,
    cfg: Config,
    *,
    motion: Optional[CameraMotion] = None,
    calibration: Optional[Calibration] = None,
    lens: Optional["LensModel"] = None,
    floor_setup=None,
    camera_view: Optional[dict] = None,
) -> Extraction:
    """Everything in stage 1 after pose estimation.

    Split out so stored landmarks can be re-run under a new algorithm without
    repeating the slow part, and so a change to the time base can be compared
    against the old one on identical landmarks.
    """
    info = raw.video
    if motion is None:
        motion = CameraMotion(
            net_px=0.0, path_px=0.0, determinate=False, n_samples=0,
            note="camera-motion check skipped",
        )

    # Lens correction goes on the landmarks before anything is measured from
    # them; the raw archive keeps what the camera actually recorded, so a
    # better lens model later can be applied to old sessions.
    series = to_pixels(lens.undistort_raw(raw) if lens is not None else raw, cfg)
    series, gap_summary = resample.fill_short_gaps(series, cfg)
    series = filters.smooth_series(series, cfg)
    segments = resample.analysis_segments(series, cfg)

    # Classified here rather than in the feature stage because two ingestion
    # decisions already depend on it: whether "no forward travel" means a
    # treadmill or a walk straight at the lens, and whether the sagittal
    # pipeline should be run at all.
    view = view_module.classify_view(series, cfg)
    speed = feasibility.assess_speed(series, motion, cfg, view=view)
    check = calibration_verify.check(calibration, series)

    return Extraction(
        info=info,
        raw=raw,
        series=series,
        segments=segments,
        camera_motion=motion,
        speed=speed,
        calibration=calibration,
        calibration_check=check,
        gap_summary=gap_summary,
        subject_px_height=subject_pixel_height(series),
        view=view,
        lens=lens,
        floor_setup=floor_setup,
        camera_view=dict(camera_view or {}),
    )


# --------------------------------------------------------------------------
# Stage 2: full session analysis
# --------------------------------------------------------------------------
@dataclass
class SessionResult:
    """A completely analysed session, ready to display or persist."""

    extraction: Extraction
    analysis: SessionAnalysis
    quality: QualityReport
    flags: FlagResult
    diagnostics: RecordingReport
    user_id: str
    session_date: str
    session_id: str
    algo_version: str = ALGO_VERSION
    assistive_device: Optional[str] = None
    artifacts_dir: Optional[str] = None
    notes: list[str] = field(default_factory=list)

    @property
    def metrics(self):
        return self.analysis.metrics

    @property
    def all_notes(self) -> list[str]:
        """Ingestion, analysis and quality caveats, de-duplicated in order."""
        seen: set[str] = set()
        out: list[str] = []
        for note in [*self.extraction.warnings, *self.analysis.notes,
                     *self.quality.notes, *self.notes]:
            if note and note not in seen:
                seen.add(note)
                out.append(note)
        return out


def analyse_video(
    video_path: str | Path,
    cfg: Config,
    *,
    user_id: str,
    session_date: Optional[str] = None,
    calibration: Optional[Calibration] = None,
    declared_device: Optional[str] = None,
    history: Optional[pd.DataFrame] = None,
    project_root: str | Path = ".",
    progress: Optional[callable] = None,
    check_camera_motion: bool = True,
    lens: Optional["LensModel"] = None,
    floor_setup=None,
    camera_view: Optional[dict] = None,
) -> SessionResult:
    """Run the whole pipeline over one video.

    ``history`` must contain only sessions strictly *before* ``session_date``;
    a session that contributes to its own baseline can never deviate from it.
    Pass ``None`` to skip the personal-trend checks entirely (absolute
    thresholds still apply).
    """
    extraction = extract_session(
        video_path, cfg, calibration=calibration, project_root=project_root,
        progress=progress, check_camera_motion=check_camera_motion, lens=lens,
        floor_setup=floor_setup, camera_view=camera_view,
    )
    return analyse_extraction(
        extraction, cfg, user_id=user_id, session_date=session_date,
        declared_device=declared_device, history=history,
    )


def analyse_extraction(
    extraction: Extraction,
    cfg: Config,
    *,
    user_id: str,
    session_date: Optional[str] = None,
    declared_device: Optional[str] = None,
    history: Optional[pd.DataFrame] = None,
) -> SessionResult:
    """Everything after pose estimation: analysis, quality, flags, diagnostics.

    Split from :func:`analyse_video` because pose estimation is nearly all of
    the cost and depends only on the video, while the flags depend on whose
    walk it is and what they have done before. A fixed sample video can then
    be tracked once and still be judged against each person's own history.
    """
    session_date = session_date or date_type.today().isoformat()
    analysis, quality, recording = _analyse_once(
        extraction, cfg, declared_device=declared_device)
    retry_notes: list[str] = []
    if not recording.no_coherent_person \
            and int((analysis.cycle_summary or {}).get("n_valid", 0) or 0) == 0:
        retry = _retry_lower_visibility(extraction, cfg)
        if retry is not None:
            retry_extraction, retry_cfg = retry
            retry_analysis, retry_quality, retry_recording = _analyse_once(
                retry_extraction, cfg, declared_device=declared_device)
            retry_valid = int(
                (retry_analysis.cycle_summary or {}).get("n_valid", 0) or 0)
            if retry_valid > 0 and not retry_recording.no_coherent_person:
                extraction = retry_extraction
                analysis = retry_analysis
                quality = retry_quality
                recording = retry_recording
                quality.low_confidence = True
                quality.low_confidence_reason = "visibility_retry"
                quality.baseline_eligible = False
                quality.baseline_ineligible_reason = "visibility retry"
                quality.components["visibility_retry"] = 0.0
                quality.notes.append(
                    "this walk was recovered at a lower landmark-visibility "
                    "threshold, so it is low-confidence and excluded from "
                    "personal baseline calculations until retried walks have "
                    "been compared with normal-threshold walks")
                retry_reason = (
                    "recovered at a lower landmark-visibility threshold; "
                    "treat as trend-only until retried walks have been "
                    "compared with normal-threshold walks")
                for metric in (*CORE_METRICS, "step_time_asymmetry_pct"):
                    if analysis.metrics.value(metric) is not None:
                        analysis.metrics.low_confidence_metrics.setdefault(
                            metric, retry_reason)
                retry_notes.append(
                    "no usable stride survived the normal landmark-visibility "
                    "threshold, so the stored landmarks were retried at "
                    f"{retry_cfg['landmarks.visibility_threshold']:.1f}; "
                    f"{retry_valid} usable stride(s) were recovered")
    if recording.no_coherent_person:
        _reject_no_coherent_person(analysis, quality)
    flags = evaluate_flags(
        analysis.metrics, quality,
        history if history is not None else pd.DataFrame(), cfg,
        view_kind=analysis.view.kind if analysis.view else None,
        measurement_hash=(analysis.walk_zone or {}).get("measurement_hash"),
        assistive_device=quality.assistive_device,
        assistive_device_source=quality.assistive_device_source,
    )

    return SessionResult(
        extraction=extraction,
        analysis=analysis,
        quality=quality,
        flags=flags,
        diagnostics=recording,
        user_id=user_id,
        session_date=session_date,
        session_id=make_session_id(user_id, session_date, str(extraction.info.path)),
        assistive_device=quality.assistive_device,
        notes=[*retry_notes, *flags.baseline_notes],
    )


def _analyse_once(extraction: Extraction, cfg: Config, *, declared_device=None):
    """Segment, score and diagnose one extraction without flagging it."""
    analysis = analyse(extraction, cfg)
    coronal = analysis.view is not None and analysis.view.kind == view_module.CORONAL
    quality = score_session(
        extraction.series, extraction.raw, cfg,
        cycles=None if coronal else analysis.cycles, passes=analysis.passes,
        n_passes=analysis.metrics.n_passes if coronal else None,
        declared_device=declared_device,
    )
    # Diagnostics describe the *recording*, and the most useful of them (how
    # many strides survived) is only known once segmentation has been
    # attempted. They run before flagging so a hallucinated body can be
    # rejected before any metric is compared with a threshold or baseline.
    recording = diagnose(extraction, analysis, cfg)
    if getattr(analysis, "interrupted", False):
        quality.baseline_eligible = False
        quality.baseline_ineligible_reason = "interrupted walk"
        quality.notes.append(
            "interrupted walk excluded from baseline/recent pooling")
    walk_zone = analysis.walk_zone or {}
    if walk_zone.get("enabled") and walk_zone.get("included_strides", 0) < walk_zone.get(
            "baseline_min_strides", 4):
        quality.baseline_eligible = False
        quality.baseline_ineligible_reason = (
            f"only {walk_zone['included_strides']} strides inside "
            f"the walk zone; {walk_zone.get('baseline_min_strides', 4)} needed")
    if (analysis.walk_zone or {}).get("low_confidence"):
        quality.low_confidence = True
        quality.low_confidence_reason = "walk_zone_ankle_fallback"
        quality.baseline_eligible = False
        quality.baseline_ineligible_reason = "walk-zone ankle fallback"
        quality.components["walk_zone_ankle_fallback"] = 0.0
        quality.notes.append(
            "more than half of included strides used the ankle fallback for "
            "footfall position, so this walk is low confidence")
    return analysis, quality, recording


def _retry_lower_visibility(extraction: Extraction, cfg: Config):
    """Rebuild trajectories from stored landmarks at a lower threshold.

    Pose estimation is not repeated.  This only runs when the normal path
    found no usable stride, and the caller accepts the retry only when it
    finds strides without tripping the person-coherence gate.
    """
    current = float(cfg["landmarks.visibility_threshold"])
    retry = float(cfg.get("landmarks.retry_visibility_threshold", current))
    if retry >= current:
        return None
    retry_cfg = cfg.with_overrides(
        {"landmarks": {"visibility_threshold": retry}})
    retry_extraction = extraction_from_raw(
        extraction.raw,
        retry_cfg,
        motion=extraction.camera_motion,
        calibration=extraction.calibration,
        lens=extraction.lens,
        floor_setup=extraction.floor_setup,
        camera_view=extraction.camera_view,
    )
    return retry_extraction, retry_cfg


def _reject_no_coherent_person(analysis: SessionAnalysis,
                               quality: QualityReport) -> None:
    """Withhold every gait result from a clip with no coherent person.

    The segmentation layer can find cycles in furniture landmarks. Keeping
    those numbers as low-confidence metrics would still let them reach cards,
    baselines, identity matching, and uploads. They are therefore removed,
    while the diagnostics retain the evidence for why the clip was rejected.
    """
    reason = (
        "no coherent walking person was found in this recording, so gait "
        "measurements were withheld"
    )
    metrics = analysis.metrics
    for metric in (*CORE_METRICS, "step_time_asymmetry_pct"):
        metrics.mark_unavailable(metric, reason)
    metrics.stride_time_mean_s = None
    metrics.stride_time_sd_s = None
    metrics.n_strides_valid = 0
    metrics.n_passes = 0
    metrics.low_confidence_metrics.clear()
    metrics.lower_bounds.clear()

    rejected_cycles = int((analysis.cycle_summary or {}).get("n_valid", 0) or 0)
    analysis.cycle_summary = {
        **(analysis.cycle_summary or {}),
        "n_valid": 0,
        "rejected_no_coherent_person": rejected_cycles,
    }
    analysis.events = []
    analysis.cycles = []
    analysis.passes = []
    analysis.range_of_motion = {}
    analysis.event_agreement_ms = None
    # Segmentation notes can quote the hallucinated cadence. Replace them so
    # the rejected numbers do not reappear in an analysis-notes panel.
    analysis.notes = [reason]

    quality.score = 0.0
    quality.low_confidence = True
    quality.baseline_eligible = False
    quality.baseline_ineligible_reason = "no coherent walking person"
    quality.components["person_coherence"] = 0.0
    quality.notes.append(
        "no coherent walking person was found, so this recording is excluded "
        "from measurement and personal baseline calculations"
    )


# --------------------------------------------------------------------------
# Stage 3: persistence
# --------------------------------------------------------------------------
def persist_session(
    result: SessionResult,
    cfg: Config,
    repository: SessionRepository,
    *,
    project_root: str | Path = ".",
    calibration_id: Optional[str] = None,
    notes: Optional[str] = None,
) -> str:
    """Write metrics, flags, events and array artifacts for one session."""
    artifacts = SessionArtifacts(
        cfg.resolve_path("storage.artifacts_root", project_root),
        result.user_id, result.session_id,
    )
    info = result.extraction.info

    artifacts.save_meta({
        "session_id": result.session_id,
        "user_id": result.user_id,
        "session_date": result.session_date,
        "algo_version": result.algo_version,
        "video": {
            "path": str(info.path), "width": info.width, "height": info.height,
            "fps": info.fps, "n_frames": info.n_frames, "warnings": info.warnings,
            "container_fps": info.container_fps,
            "dropped_frames": info.dropped_frames,
            "max_gap_frames": info.max_gap_frames,
        },
        "cycle_summary": result.analysis.cycle_summary,
        "walk_zone": walk_zone_public_report(result.analysis.walk_zone),
        "range_of_motion": result.analysis.range_of_motion,
        "camera_side": result.analysis.camera_side,
        "view_kind": result.analysis.view.kind if result.analysis.view else None,
        "direction_method": result.analysis.direction_method,
        "event_agreement_ms": result.analysis.event_agreement_ms,
        "notes": result.all_notes,
        "recording_diagnostics": [
            {"code": d.code, "severity": d.severity, "title": d.title,
             "detail": d.detail, "fix": d.fix, "measured": d.measured}
            for d in result.diagnostics.diagnostics
        ],
        "recording_measurements": result.diagnostics.measurements,
    })
    if cfg["storage.keep_raw_landmarks"]:
        mask = (result.analysis.walk_zone or {}).get("_included_frame_mask")
        artifacts.save_raw_landmarks(result.extraction.raw, frame_mask=mask)
    artifacts.save_angle_curves(result.analysis.angles)
    result.artifacts_dir = str(artifacts.dir)

    speed = result.extraction.speed
    record = SessionRecord(
        user_id=result.user_id,
        session_date=result.session_date,
        video_source=str(info.path),
        algo_version=result.algo_version,
        metrics=result.analysis.metrics,
        quality=result.quality,
        session_id=result.session_id,
        calibration_id=calibration_id or (
            result.extraction.calibration.calibration_id
            if result.extraction.calibration else None
        ),
        video_fps=info.fps,
        video_width=info.width,
        video_height=info.height,
        camera_side=result.analysis.camera_side,
        view_kind=result.analysis.view.kind if result.analysis.view else None,
        measurement_hash=(result.analysis.walk_zone or {}).get("measurement_hash"),
        assistive_device=result.assistive_device,
        speed_feasibility={
            "feasible": speed.feasible,
            "subject_translation_frac": speed.subject_translation_frac,
            "camera_motion_frac": speed.camera_motion_frac,
            "reason": speed.reason,
        },
        artifacts_dir=result.artifacts_dir,
        notes=notes,
        recording_diagnostics=[
            {"code": d.code, "severity": d.severity, "title": d.title}
            for d in result.diagnostics.diagnostics
        ],
    )
    session_id = repository.upsert_session(record)
    repository.save_flags(session_id, result.flags.flags)
    repository.save_events(session_id, result.analysis.events)
    return session_id
