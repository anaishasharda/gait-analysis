"""Per-session artifact directory: raw landmarks, angle curves, reports.

Layout::

    <artifacts_root>/<user_id>/<session_id>/
        meta.json          video info, algo version, ingestion warnings
        landmarks.parquet  raw MediaPipe output, one row per frame
        angles.npz         joint angle curves, 0-100% of cycle
        report.html        generated trend/session report

Raw landmarks are retained deliberately. When the segmentation or filtering
changes, every historical session must be re-derivable under the new algorithm;
otherwise the upgrade puts a step change into each user's trend line that is
indistinguishable from a real change in their walking. Re-running MediaPipe over
archived video would also work but costs orders of magnitude more time, and the
video may not be kept.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ..pose.schema import LANDMARK_NAMES
from ..types import AngleCurves, RawLandmarks, VideoInfo

_LANDMARK_COLUMNS = [
    f"{name}_{suffix}" for name in LANDMARK_NAMES for suffix in ("x", "y", "z", "v")
]


class SessionArtifacts:
    """Filesystem accessor for one session's array data."""

    def __init__(self, root: str | Path, user_id: str, session_id: str):
        self.dir = Path(root) / user_id / session_id
        self.user_id = user_id
        self.session_id = session_id

    # -- paths -----------------------------------------------------------
    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    @property
    def landmarks_path(self) -> Path:
        return self.dir / "landmarks.parquet"

    @property
    def angles_path(self) -> Path:
        return self.dir / "angles.npz"

    @property
    def report_path(self) -> Path:
        return self.dir / "report.html"

    @property
    def overlay_path(self) -> Path:
        """The annotated playback video, kept with the rest of the session."""
        return self.dir / "annotated.mp4"

    def ensure(self) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        return self.dir

    # -- meta ------------------------------------------------------------
    def save_meta(self, meta: dict) -> Path:
        self.ensure()
        self.meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
        return self.meta_path

    def load_meta(self) -> dict:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    # -- raw landmarks ---------------------------------------------------
    def save_raw_landmarks(self, raw: RawLandmarks, frame_mask=None) -> Path:
        """Write the raw archive as one wide row per frame.

        With a walk-zone frame mask, landmarks outside included strides are
        discarded before writing: rows remain for timing, but positions do not.
        """
        self.ensure()
        n = raw.n_frames
        block = np.concatenate(
            [raw.xy, raw.z[..., None], raw.visibility[..., None]], axis=2
        ).astype(float)  # (n, 33, 4)
        detected = raw.detected.copy()
        if frame_mask is not None:
            mask = np.asarray(frame_mask, dtype=bool)
            if mask.shape[0] == n:
                block[~mask] = np.nan
                detected[~mask] = False
        frame = pd.DataFrame(block.reshape(n, -1), columns=_LANDMARK_COLUMNS)
        frame.insert(0, "detected", detected)
        # Which rows are real frames and which stand in for frames the camera
        # skipped. Without it a reprocessed session would re-run its gap
        # rows as if they were undetected poses, and the overlay could not
        # line its rows up with the video file.
        frame.insert(0, "observed", raw.observed_mask)
        frame.insert(0, "t", raw.t)
        frame.insert(0, "frame", np.arange(n))
        frame.to_parquet(self.landmarks_path, index=False)
        return self.landmarks_path

    def load_raw_landmarks(self, video: Optional[VideoInfo] = None) -> RawLandmarks:
        """Read the raw archive back for reprocessing under a new algorithm."""
        frame = pd.read_parquet(self.landmarks_path)
        n = len(frame)
        block = frame[_LANDMARK_COLUMNS].to_numpy(dtype=float).reshape(n, len(LANDMARK_NAMES), 4)

        if video is None:
            meta = self.load_meta().get("video", {})
            video = VideoInfo(
                path=Path(meta.get("path", "unknown")),
                width=int(meta["width"]),
                height=int(meta["height"]),
                fps=float(meta["fps"]),
                n_frames=n,
                warnings=list(meta.get("warnings", [])),
                container_fps=meta.get("container_fps"),
                dropped_frames=int(meta.get("dropped_frames", 0) or 0),
                max_gap_frames=int(meta.get("max_gap_frames", 0) or 0),
            )

        # Archives written before timing was rebuilt have no such column;
        # every row in them is a decoded frame.
        observed = (
            frame["observed"].to_numpy(dtype=bool) if "observed" in frame else None
        )
        return RawLandmarks(
            t=frame["t"].to_numpy(dtype=float),
            xy=block[:, :, 0:2],
            z=block[:, :, 2],
            visibility=block[:, :, 3],
            detected=frame["detected"].to_numpy(dtype=bool),
            video=video,
            observed=observed,
        )

    # -- angle curves ----------------------------------------------------
    def save_angle_curves(self, angles: AngleCurves) -> Path:
        self.ensure()
        np.savez_compressed(self.angles_path, percent=angles.percent, **angles.curves)
        return self.angles_path

    def load_angle_curves(self) -> AngleCurves:
        with np.load(self.angles_path) as data:
            percent = data["percent"]
            curves = {key: data[key] for key in data.files if key != "percent"}
        return AngleCurves(percent=percent, curves=curves)

    def __repr__(self) -> str:  # pragma: no cover
        return f"SessionArtifacts({self.dir})"
