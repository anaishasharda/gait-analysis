"""Which lens and floor calibration a recording is measured with.

Both live as files in the storage folder rather than in edge.yaml: they are
measured on site through the live view (``/calibrate``) or ``gaitedge
lens-calibrate``, by the service account, which cannot write /etc. They are
read afresh for every walk, so a new calibration applies from the next walk
with no restart.

* ``lens.json`` -- this camera's lens distortion. Belongs to the camera, so it
  survives moving it.
* ``floor.json`` -- four tape marks on the hallway floor. Belongs to where the
  camera is: re-mark after moving or knocking it.

Order of preference for walking speed: the floor marks, then
``processing.coverage_m`` (one scale, right only on the taped line), then none
(no speed; every other measure is unaffected). A calibration that does not
fit the recording (a different picture shape) is skipped with a note in the
result rather than applied wrongly.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from .settings import Settings

LENS_FILE = "lens.json"
FLOOR_FILE = "floor.json"


def lens_path(settings: Settings) -> Path:
    return settings.root / LENS_FILE


def floor_path(settings: Settings) -> Path:
    return settings.root / FLOOR_FILE


def load_lens(settings: Settings):
    from gaitscreen.calibration.lens import LensModel

    return LensModel.load(lens_path(settings))


def load_floor(settings: Settings):
    from gaitscreen.calibration.floor import FloorSetup

    return FloorSetup.load(floor_path(settings))


def for_video(settings: Settings, width: int, height: int) -> tuple[object, object, dict]:
    """``(calibration, lens, report)`` for a recording of this size.

    ``report`` goes into the result so the server can tell how speed was
    measured, and why not if it was not.
    """
    from gaitscreen.calibration.model import Calibration, CalibrationError
    from gaitscreen.calibration.setup import CameraSetup

    notes: list[str] = []
    report: dict = {"lens": None, "speed_from": None, "notes": notes}

    lens = None
    try:
        lens = load_lens(settings)
        if lens is not None:
            lens.scaled_to(width, height)          # raises on a different shape
            report["lens"] = lens.describe()
    except (CalibrationError, ValueError, KeyError) as exc:
        notes.append(f"lens correction not applied: {exc}")
        lens = None

    calibration = None
    try:
        floor = load_floor(settings)
        if floor is not None:
            calibration = floor.calibration_for(width, height, lens=lens,
                                                user_id=f"device-{settings.device_id}")
            report["speed_from"] = f"floor marks ({floor.describe()})"
    except (CalibrationError, ValueError, KeyError) as exc:
        notes.append(f"floor marks not used: {exc}")

    coverage = settings["processing.coverage_m"]
    if calibration is None and coverage:
        if lens is not None:
            # The tape marks were put where the picture's edges meet the
            # walking line; through a wide lens those edges are further apart
            # than the picture's width suggests, so measure between them in
            # the corrected picture. The walking line is taken as mid-height.
            edges = lens.undistort_px([[0, height / 2], [width, height / 2]], width, height)
            calibration = Calibration.from_two_points(
                f"device-{settings.device_id}", edges[0], edges[1], float(coverage),
                width, height)
        else:
            setup = CameraSetup(float(coverage), f"device-{settings.device_id}", "")
            calibration = setup.calibration_for(width, height)
        report["speed_from"] = f"coverage length {float(coverage):g} m (taped line only)"
    if calibration is None:
        notes.append("no floor marks or coverage length: walking speed not measured")
    return calibration, lens, report


def describe(settings: Settings) -> dict:
    """Plain status for ``doctor`` and ``status``."""
    out = {}
    try:
        lens = load_lens(settings)
        out["lens"] = lens.describe() if lens else "none (fine for a standard lens)"
    except Exception as exc:  # noqa: BLE001
        out["lens"] = f"unreadable: {exc}"
    try:
        floor = load_floor(settings)
        out["floor"] = floor.describe() if floor else "none"
    except Exception as exc:  # noqa: BLE001
        out["floor"] = f"unreadable: {exc}"
    out["coverage_m"] = settings["processing.coverage_m"]
    return out
