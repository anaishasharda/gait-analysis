"""Floor calibration from four tape marks: speed wherever the person walks.

A single pixels-to-metres scale (:mod:`.setup`) is only right on the line it
was measured on. In a hallway people do not keep to a taped line: someone
30 cm further from a camera 2 m away reads 15% slow. Four marks at the corners
of a rectangle on the floor fix the whole floor plane instead (a homography),
and speed is then taken from the ankles, which are on that plane, wherever
across the hallway they are.

Marking it out::

        D ─────────── length ─────────── C      far side of the walking area
        │                                 │
      depth                             depth
        │                                 │
        A ─────────── length ─────────── B      near side (closer to the camera)

Corners are clicked in the order A, B, C, D (near-left, near-right, far-right,
far-left, as seen in the picture). The rectangle should be as long as the view
allows along the walk and as deep as the strip people actually walk in.
Measuring one diagonal as well catches the commonest marking mistake, a
"rectangle" that is not square, which no amount of care in clicking can fix.

The points are stored as fractions of the picture, so the same marks serve
any resolution of the same shape. With a lens model they are corrected for
lens distortion before the plane is fitted, and the ankles are corrected the
same way during analysis, so both live in the same distortion-free picture.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .model import Calibration, CalibrationError

#: Smallest believable rectangle sides, in metres.
MIN_LENGTH_M, MIN_DEPTH_M = 1.0, 0.3
MAX_SIDE_M = 30.0
#: A measured diagonal this far from the rectangle's is not a rectangle.
DIAGONAL_TOLERANCE = 0.02


@dataclass
class FloorSetup:
    points: list[list[float]]     # A, B, C, D as fractions of width / height, y down
    length_m: float               # A-B (and D-C): along the walk
    depth_m: float                # A-D (and B-C): across the walk
    width: int                    # picture the marks were clicked on
    height: int
    diagonal_m: Optional[float] = None
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    notes: str = ""
    boundary_rule: str = "auto"  # auto | strict | hip_midpoint
    body_height_near_frac: Optional[float] = None
    body_height_far_frac: Optional[float] = None
    validated_at: Optional[str] = None

    @classmethod
    def from_pixels(cls, pixels: Sequence[Sequence[float]], width: int, height: int, *,
                    length_m: float, depth_m: float, diagonal_m: Optional[float] = None,
                    lens=None) -> "FloorSetup":
        """Build and check a setup from four clicked pixels (A, B, C, D)."""
        pts = np.asarray(pixels, dtype=float)
        if pts.shape != (4, 2) or not np.isfinite(pts).all():
            raise CalibrationError("mark exactly four corners: A, B, C, D")
        setup = cls(points=(pts / (width, height)).round(6).tolist(), length_m=float(length_m),
                    depth_m=float(depth_m), width=int(width), height=int(height),
                    diagonal_m=float(diagonal_m) if diagonal_m else None)
        warnings = setup.check(lens)
        setup.notes = "; ".join(warnings)
        return setup

    @property
    def floor_points_m(self) -> list[list[float]]:
        L, D = self.length_m, self.depth_m
        return [[0.0, 0.0], [L, 0.0], [L, D], [0.0, D]]

    # -- checks ----------------------------------------------------------------
    def check(self, lens=None) -> list[str]:
        """Refuse marks that cannot be right; return warnings for doubtful ones."""
        L, D = self.length_m, self.depth_m
        if not (MIN_LENGTH_M <= L <= MAX_SIDE_M):
            raise CalibrationError(f"length {L:g} m: expected {MIN_LENGTH_M:g}-{MAX_SIDE_M:g} m "
                                   "(metres, along the walk)")
        if not (MIN_DEPTH_M <= D <= MAX_SIDE_M):
            raise CalibrationError(f"depth {D:g} m: expected {MIN_DEPTH_M:g}-{MAX_SIDE_M:g} m "
                                   "(metres, across the walk)")
        if self.diagonal_m:
            expected = float(np.hypot(L, D))
            off = abs(self.diagonal_m - expected) / expected
            if off > DIAGONAL_TOLERANCE:
                raise CalibrationError(
                    f"the diagonal measures {self.diagonal_m:.2f} m but a {L:g} x {D:g} m "
                    f"rectangle's is {expected:.2f} m ({off:.0%} off): the marks are not a "
                    "rectangle. Re-mark the far side so the diagonals match.")
        px = self._pixels(self.width, self.height, lens)
        a, b, c, d = px
        # The marks must go round the rectangle without crossing, in the order
        # asked for; a swapped pair gives a twisted plane that still "fits".
        signs = [np.sign(_cross(px[(i + 1) % 4] - px[i], px[(i + 2) % 4] - px[(i + 1) % 4]))
                 for i in range(4)]
        if len(set(signs)) != 1 or 0 in signs:
            raise CalibrationError("the four marks cross over or are not in the order A, B, C, "
                                   "D (near-left, near-right, far-right, far-left)")
        if (a[1] + b[1]) / 2 <= (c[1] + d[1]) / 2:
            raise CalibrationError("A and B should be the near marks, lower in the picture "
                                   "than C and D")
        if b[0] <= a[0] or c[0] <= d[0]:
            raise CalibrationError("A should be left of B, and D left of C")
        warnings = []
        span = (np.hypot(*(b - a)) + np.hypot(*(c - d))) / 2 / self.width
        if span < 0.4:
            warnings.append(f"the marks span only {span:.0%} of the picture's width; marks "
                            "further apart along the walk give a steadier scale")
        if not self.diagonal_m:
            warnings.append("no diagonal measured, so whether the marks form a true "
                            "rectangle was not checked")
        return warnings

    # -- use -------------------------------------------------------------------
    def _pixels(self, width: int, height: int, lens=None) -> np.ndarray:
        if abs(width / height - self.width / self.height) > 0.01:
            raise CalibrationError(
                f"the floor was marked on a {self.width}x{self.height} picture and this "
                f"video is {width}x{height}, a different shape; mark the floor again")
        px = np.asarray(self.points, dtype=float) * (width, height)
        if lens is not None:
            px = lens.undistort_px(px, width, height)
            if not np.isfinite(px).all():
                raise CalibrationError("a floor mark is outside the area the lens "
                                       "calibration covers; recalibrate the lens")
        return px

    def calibration_for(self, width: int, height: int, *, lens=None,
                        user_id: str = "__floor__", **kwargs) -> Calibration:
        """A homography calibration for a video of this size (corrected pixels if ``lens``)."""
        px = self._pixels(width, height, lens)
        calibration = Calibration.from_floor_points(
            user_id, px.tolist(), self.floor_points_m, int(width), int(height),
            notes=self.notes or None, **kwargs)
        # Fitting four points always "succeeds"; check it reproduces them.
        back = calibration.image_to_floor(px)
        if np.abs(back - np.asarray(self.floor_points_m)).max() > 0.01:
            raise CalibrationError("the four marks do not define a usable floor plane")
        return calibration

    def grid_lines(self, width: int, height: int, *, lens=None,
                   step_m: float = 0.5, beyond_m: float = 0.0) -> list[np.ndarray]:
        """Floor lines every ``step_m``, as picture pixels, for checking by eye.

        Drawn back onto the camera's own picture (re-distorted through the
        lens if there is one), the grid should sit on the floor: parallel to
        the hallway's edges and through the tape marks. If it does not, the
        marks were clicked or measured wrongly.
        """
        calibration = self.calibration_for(width, height, lens=lens)
        inverse = np.linalg.inv(calibration.homography)
        L, D = self.length_m, self.depth_m
        lines = []
        xs = np.arange(-beyond_m, L + beyond_m + 1e-9, step_m)
        ys = np.arange(0.0, D + 1e-9, step_m)
        if ys[-1] < D - 1e-6:
            ys = np.append(ys, D)
        for x in xs:
            lines.append(np.array([[x, y] for y in np.linspace(0, D, 20)]))
        for y in ys:
            lines.append(np.array([[x, y] for x in np.linspace(xs[0], xs[-1], 40)]))
        out = []
        for line in lines:
            h = np.column_stack([line, np.ones(len(line))]) @ inverse.T
            px = h[:, :2] / h[:, 2:3]
            if lens is not None:
                px = lens.distort_px(px, width, height)
            out.append(px)
        return out

    # -- storage ---------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"kind": "gaitscreen.floor/1", "points": self.points, "length_m": self.length_m,
                "depth_m": self.depth_m, "diagonal_m": self.diagonal_m, "width": self.width,
                "height": self.height, "created_at": self.created_at, "notes": self.notes,
                "boundary_rule": self.boundary_rule,
                "body_height_near_frac": self.body_height_near_frac,
                "body_height_far_frac": self.body_height_far_frac,
                "validated_at": self.validated_at}

    @classmethod
    def from_dict(cls, data: dict) -> "FloorSetup":
        return cls(points=[list(map(float, p)) for p in data["points"]],
                   length_m=float(data["length_m"]), depth_m=float(data["depth_m"]),
                   width=int(data["width"]), height=int(data["height"]),
                   diagonal_m=data.get("diagonal_m"), created_at=data.get("created_at", ""),
                   notes=data.get("notes", ""),
                   boundary_rule=data.get("boundary_rule", "auto"),
                   body_height_near_frac=data.get("body_height_near_frac"),
                   body_height_far_frac=data.get("body_height_far_frac"),
                   validated_at=data.get("validated_at"))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Optional["FloorSetup"]:
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8"))) if path.exists() \
            else None

    def describe(self) -> str:
        return f"{self.length_m:g} m x {self.depth_m:g} m floor rectangle"


def _cross(u, v) -> float:
    return float(u[0] * v[1] - u[1] * v[0])
