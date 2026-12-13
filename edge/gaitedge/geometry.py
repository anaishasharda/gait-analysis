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
* ``motion_region.json`` -- the polygon in the picture where motion may start
  a recording. Also belongs to where the camera is.

Order of preference for walking speed: the floor marks, then
``processing.coverage_m`` (one scale, right only on the taped line), then none
(no speed; every other measure is unaffected). A calibration that does not
fit the recording (a different picture shape) is skipped with a note in the
result rather than applied wrongly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from .settings import Settings

LENS_FILE = "lens.json"
FLOOR_FILE = "floor.json"
MOTION_REGION_FILE = "motion_region.json"


def lens_path(settings: Settings) -> Path:
    return settings.root / LENS_FILE


def floor_path(settings: Settings) -> Path:
    return settings.root / FLOOR_FILE


def motion_region_path(settings: Settings) -> Path:
    return settings.root / MOTION_REGION_FILE


@dataclass(frozen=True)
class MotionRegion:
    """Polygon where motion counts, in normalized picture coordinates.

    Points are ``(x, y)`` fractions of picture width and height, so the same
    region survives a resolution change. It does not survive a crop change:
    ``sensor_mode: auto`` can show a centre crop while ``full`` shows the
    whole lens, so the camera backend, sensor mode and picture shape are
    stored with the points and checked before the region is used. It is
    deliberately separate from the floor marks: the floor rectangle covers
    feet, while this polygon must cover the resident's whole body and
    exclude doors, windows and TVs.
    """

    points: tuple[tuple[float, float], ...]
    camera_backend: Optional[str] = None
    sensor_mode: Optional[str] = None
    rotate: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None

    @classmethod
    def from_points(cls, points: Sequence[Sequence[float]], *,
                    camera_backend: Optional[str] = None,
                    sensor_mode: Optional[str] = None,
                    rotate: Optional[int] = None,
                    width: Optional[int] = None,
                    height: Optional[int] = None,
                    check_area: bool = True) -> "MotionRegion":
        try:
            parsed = tuple((float(x), float(y)) for x, y in points)
        except (TypeError, ValueError) as exc:
            raise ValueError("motion region points must be [x, y] pairs") from exc
        if len(parsed) < 3:
            raise ValueError("click at least three points around the hallway")
        if len(parsed) > 32:
            raise ValueError("motion region has too many points; use 32 or fewer")
        if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in parsed):
            raise ValueError("motion region points must lie inside the picture")
        region = cls(parsed, camera_backend=camera_backend,
                     sensor_mode=sensor_mode, rotate=rotate,
                     width=width, height=height)
        if region._self_intersects():
            raise ValueError("motion region outline crosses itself; click around "
                             "the hallway in order")
        if check_area and not 0.05 <= region.area_frac <= 0.95:
            raise ValueError(
                "motion region must cover between 5% and 95% of the picture")
        return region

    @property
    def area_frac(self) -> float:
        total = 0.0
        for (x1, y1), (x2, y2) in zip(self.points, self.points[1:] + self.points[:1]):
            total += x1 * y2 - x2 * y1
        return abs(total) / 2.0

    def _self_intersects(self) -> bool:
        def orientation(a, b, c):
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

        def crosses(a, b, c, d):
            return (orientation(a, b, c) * orientation(a, b, d) < 0
                    and orientation(c, d, a) * orientation(c, d, b) < 0)

        edges = list(zip(self.points, self.points[1:] + self.points[:1]))
        for i, (a, b) in enumerate(edges):
            for c, d in edges[i + 2:]:
                if len({a, b, c, d}) < 4:
                    continue
                if crosses(a, b, c, d):
                    return True
        return False

    def describe(self) -> str:
        view = f", {self.sensor_mode} view" if self.sensor_mode else ""
        return (f"{len(self.points)} points, {self.area_frac:.0%} of the "
                f"picture{view}")

    def view_warning(self, settings: Settings) -> Optional[str]:
        """Why this region does not fit the current camera view, if it does not."""
        backend = str(settings["camera.backend"])
        sensor_mode = str(settings["camera.sensor_mode"])
        rotate = int(settings["camera.rotate"])
        width = int(settings["camera.width"])
        height = int(settings["camera.height"])
        if rotate in (90, 270):
            width, height = height, width
        if self.camera_backend and self.camera_backend != backend:
            return (f"motion region was marked with camera backend "
                    f"{self.camera_backend}, but the camera is now {backend}; "
                    "mark it again at /calibrate")
        if self.sensor_mode and self.sensor_mode != sensor_mode:
            return (f"motion region was marked in sensor_mode "
                    f"{self.sensor_mode}, but the camera is now "
                    f"{sensor_mode}; the crop shows a different part of the "
                    "scene, so mark it again at /calibrate")
        if self.rotate is not None and self.rotate != rotate:
            return (f"motion region was marked with camera rotate "
                    f"{self.rotate}, but the camera is now {rotate}; "
                    "mark it again at /calibrate")
        if self.width and self.height and abs(
                width / height - self.width / self.height) > 0.01:
            return (f"motion region was marked on a {self.width}x{self.height} "
                    f"picture and the camera is now {width}x{height}, a "
                    "different shape; mark it again at /calibrate")
        return None

    def to_dict(self) -> dict:
        return {"points": [list(point) for point in self.points],
                "area_frac": self.area_frac,
                "camera_backend": self.camera_backend,
                "sensor_mode": self.sensor_mode, "rotate": self.rotate,
                "width": self.width, "height": self.height}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Optional["MotionRegion"]:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_points(
            data.get("points") or [],
            camera_backend=data.get("camera_backend"),
            sensor_mode=data.get("sensor_mode"), rotate=data.get("rotate"),
            width=data.get("width"), height=data.get("height"))


def load_motion_region(settings: Settings) -> Optional[MotionRegion]:
    return MotionRegion.load(motion_region_path(settings))


def load_lens(settings: Settings):
    from gaitscreen.calibration.lens import LensModel

    return LensModel.load(lens_path(settings))


def load_floor(settings: Settings):
    from gaitscreen.calibration.floor import FloorSetup

    return FloorSetup.load(floor_path(settings))


def derived_motion_region(settings: Settings, width: int, height: int):
    """Trigger polygon derived from the floor rectangle.

    Floor rectangle plus about one stride at each end, expanded upward to
    body height.  Extensions are trigger-only and never measured.  A manually
    saved motion region overrides this derived region.
    """
    import numpy as np

    floor = load_floor(settings)
    if floor is None:
        return None
    lens = None
    try:
        lens = load_lens(settings)
        if lens is not None:
            lens.scaled_to(width, height)
    except Exception:
        lens = None
    calibration = floor.calibration_for(width, height, lens=lens)
    extension = float(settings.get("trigger.extension_stride_m", 0.7))
    floor_points = np.array([
        [-extension, 0.0], [floor.length_m + extension, 0.0],
        [floor.length_m + extension, floor.depth_m], [-extension, floor.depth_m],
    ], dtype=float)
    inverse = np.linalg.inv(calibration.homography)
    homogeneous = np.column_stack([floor_points, np.ones(len(floor_points))]) @ inverse.T
    pixels = homogeneous[:, :2] / homogeneous[:, 2:3]
    if lens is not None:
        pixels = lens.distort_px(pixels, width, height)
    a, b, c, d = pixels
    margin = 1.0 + float(settings.get("trigger.body_height_margin_frac", 0.15))
    near_h = float(floor.body_height_near_frac or 0.90) * height * margin
    far_h = float(floor.body_height_far_frac or 0.75) * height * margin
    polygon_px = [a, b, b - [0, near_h], c - [0, far_h], d - [0, far_h], d]
    points = tuple(
        (float(min(1.0, max(0.0, x / width))),
         float(min(1.0, max(0.0, y / height))))
        for x, y in polygon_px)
    return MotionRegion.from_points(
        points, camera_backend=str(settings["camera.backend"]),
        sensor_mode=str(settings["camera.sensor_mode"]),
        rotate=int(settings["camera.rotate"]), width=width, height=height,
        check_area=False)


def effective_motion_region(settings: Settings, width: int, height: int):
    """Manual motion region if saved and valid, otherwise derived region."""
    region = load_motion_region(settings)
    if region is not None and not region.view_warning(settings):
        return region
    return derived_motion_region(settings, width, height)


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
    floor = None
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
        floor = None
    report["_floor_setup"] = floor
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
    try:
        region = load_motion_region(settings)
        warning = region.view_warning(settings) if region else None
        out["motion_region"] = (
            f"not used: {warning}" if warning else
            region.describe() if region else "none (whole picture)")
    except Exception as exc:  # noqa: BLE001
        out["motion_region"] = f"unreadable: {exc}"
    out["coverage_m"] = settings["processing.coverage_m"]
    return out
