"""Lens correction: undoing a wide-angle lens's barrel distortion.

A wide lens (the Raspberry Pi Camera Module 3 Wide sees 102 degrees across)
bends straight lines outwards and shrinks things near the edges of the
picture. Timing measures do not care, but anything measured in pixels does:
a step near the edge looks shorter than the same step in the middle, and a
single pixels-to-metres scale reads speed high in the middle of the frame and
low at the edges. A floor homography cannot absorb it either -- it assumes
straight lines stay straight.

The correction is measured once per camera, from a printed checkerboard held
in front of it in a range of positions (:class:`BoardCollector`), and stored
as a standard OpenCV camera model. It is applied to the **landmarks**, not the
video: a few hundred points per frame instead of a million pixels, so it
costs nothing on a Raspberry Pi, and the recording stays exactly as captured.

A model only describes the camera at the shape of picture it was measured at.
At another resolution with the same shape it is rescaled (valid as long as
the camera delivers the same field of view, which is true of a scaled mode
but not of a cropped one); at a different shape it is refused.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

from .model import CalibrationError

#: A good calibration reprojects the board corners to within this (pixels).
GOOD_RMS_PX = 1.0
#: Share of the picture the board corners must have covered, in a 6 x 4 grid.
#: Distortion is strongest at the edges; a model fitted only to the middle
#: extrapolates there, which is exactly where it is needed.
MIN_COVERAGE = 0.75
MIN_VIEWS = 12


@dataclass
class LensModel:
    width: int
    height: int
    camera_matrix: np.ndarray          # 3 x 3
    dist_coeffs: np.ndarray            # OpenCV order: k1 k2 p1 p2 k3 [k4 k5 k6]
    rms_px: float = float("nan")
    #: Error on boards left out of the fit: the honest measure of the model.
    held_out_px: float = float("nan")
    n_views: int = 0
    coverage: float = float("nan")
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    notes: str = ""

    @property
    def error_px(self) -> float:
        """The model's error: on unseen boards if measured, else on its own."""
        return self.held_out_px if np.isfinite(self.held_out_px) else self.rms_px

    # -- geometry ------------------------------------------------------------
    def scaled_to(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Camera matrix and coefficients for a picture of this size."""
        if (width, height) == (self.width, self.height):
            return self.camera_matrix, self.dist_coeffs
        if abs(width / height - self.width / self.height) > 0.01:
            raise CalibrationError(
                f"the lens was calibrated on {self.width}x{self.height} pictures and "
                f"this video is {width}x{height}, a different shape; calibrate the lens "
                "again at this resolution")
        s = width / self.width
        matrix = self.camera_matrix.copy()
        matrix[0, :] *= s
        matrix[1, :] *= height / self.height
        return matrix, self.dist_coeffs

    def undistort_px(self, points, width: int, height: int) -> np.ndarray:
        """Where image points (y down) would be through a distortion-free lens.

        Points the model cannot map reliably -- far outside the area the board
        covered, where the polynomial turns over -- come back NaN rather than
        as a confident wrong position.
        """
        import cv2

        matrix, dist = self.scaled_to(width, height)
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        out = np.full_like(pts, np.nan)
        ok = np.isfinite(pts).all(axis=1)
        if ok.any():
            criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-7)
            src = pts[ok].reshape(-1, 1, 2)
            # The default 5 iterations leave several pixels of error at the
            # corners of a wide lens; OpenCV 4 takes the stopping rule through
            # a separate function, OpenCV 5 through undistortPoints itself.
            if hasattr(cv2, "undistortPointsIter"):
                mapped = cv2.undistortPointsIter(src, matrix, dist, None, matrix, criteria)
            else:
                mapped = cv2.undistortPoints(src, matrix, dist, R=None, P=matrix,
                                             criteria=criteria)
            mapped = mapped.reshape(-1, 2)
            # The inverse is iterative; check it by going forwards again.
            back = self._distort(mapped, matrix, dist)
            good = np.linalg.norm(back - pts[ok], axis=1) < 0.5
            mapped[~good] = np.nan
            out[ok] = mapped
        return out

    def distort_px(self, points, width: int, height: int) -> np.ndarray:
        """Inverse of :meth:`undistort_px`: where a corrected point is in the picture."""
        matrix, dist = self.scaled_to(width, height)
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        out = np.full_like(pts, np.nan)
        ok = np.isfinite(pts).all(axis=1)
        if ok.any():
            out[ok] = self._distort(pts[ok], matrix, dist)
        return out

    @staticmethod
    def _distort(points: np.ndarray, matrix: np.ndarray, dist: np.ndarray) -> np.ndarray:
        import cv2

        normalised = (points - matrix[:2, 2]) / np.diag(matrix)[:2]
        rays = np.column_stack([normalised, np.ones(len(normalised))])
        projected, _ = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3),
                                         matrix, dist)
        return projected.reshape(-1, 2)

    def undistort_raw(self, raw):
        """A copy of raw landmarks (normalised, y down) as a distortion-free lens sees them.

        Still normalised by the frame size, so a corrected point near an edge
        can fall slightly outside 0..1. That is correct: a wide lens squeezes
        more than a pinhole frame's worth of the world into its picture.
        """
        w, h = raw.video.width, raw.video.height
        n, k, _ = raw.xy.shape
        flat = raw.xy.reshape(-1, 2) * (w, h)
        corrected = self.undistort_px(flat, w, h) / (w, h)
        return replace(raw, xy=corrected.reshape(n, k, 2))

    # -- storage -------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"kind": "gaitscreen.lens/1", "width": self.width, "height": self.height,
                "camera_matrix": self.camera_matrix.tolist(),
                "dist_coeffs": np.asarray(self.dist_coeffs).ravel().tolist(),
                "rms_px": _num(self.rms_px), "held_out_px": _num(self.held_out_px),
                "n_views": self.n_views,
                "coverage": _num(self.coverage), "created_at": self.created_at,
                "notes": self.notes}

    @classmethod
    def from_dict(cls, data: dict) -> "LensModel":
        return cls(width=int(data["width"]), height=int(data["height"]),
                   camera_matrix=np.asarray(data["camera_matrix"], dtype=np.float64),
                   dist_coeffs=np.asarray(data["dist_coeffs"], dtype=np.float64),
                   rms_px=float(data.get("rms_px") or "nan"),
                   held_out_px=float(data.get("held_out_px") or "nan"),
                   n_views=int(data.get("n_views") or 0),
                   coverage=float(data.get("coverage") or "nan"),
                   created_at=data.get("created_at", ""), notes=data.get("notes", ""))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        temporary.replace(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Optional["LensModel"]:
        path = Path(path)
        if not path.exists():
            return None
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def describe(self) -> str:
        k = np.asarray(self.dist_coeffs).ravel()
        return (f"{self.width}x{self.height}, {self.n_views} views, {self.notes or 'model'}, "
                f"error {self.held_out_px:.2f} px on unseen boards, board covered "
                f"{self.coverage:.0%} of the picture, k1 {k[0]:+.3f}")


# -- measuring a lens ---------------------------------------------------------
@dataclass
class BoardView:
    corners: np.ndarray        # (n, 2) pixels
    centre: tuple[float, float]
    size: float                # share of the picture's width the board spans


class BoardCollector:
    """Picks a varied set of sharp checkerboard views from a stream of frames.

    Waving a board in front of a camera for a minute gives hundreds of nearly
    identical frames; a good calibration needs views spread over the whole
    picture, near and far, tilted and square on. A new view is kept only if it
    is sharp and adds something: a part of the picture not yet covered, or a
    distance not yet seen there.
    """

    GRID = (6, 4)

    def __init__(self, pattern: tuple[int, int], width: int, height: int,
                 max_views: int = 40):
        self.pattern = tuple(pattern)
        self.width, self.height = width, height
        self.max_views = max_views
        self.views: list[BoardView] = []
        self._cells = np.zeros(self.GRID[::-1], dtype=int)   # corners seen per cell

    def feed(self, image: Optional[np.ndarray], corners: Optional[np.ndarray] = None
             ) -> Optional[str]:
        """Offer a frame (or corners already found in one).

        Returns why it was kept, or None if it was not.
        """
        if len(self.views) >= self.max_views:
            return None
        if corners is None and image is not None:
            corners = find_board(image, self.pattern)
        if corners is None:
            return None
        centre = corners.mean(axis=0)
        size = float(np.ptp(corners[:, 0]) / self.width)
        for view in self.views:
            if (np.hypot(*(np.subtract(centre, view.centre) / self.width)) < 0.06
                    and abs(size - view.size) < 0.08):
                return None   # too like one already kept
        cells = self._cells_of(corners)
        new_cells = int((self._cells[cells[:, 1], cells[:, 0]] == 0).sum())
        if new_cells == 0 and len(self.views) >= MIN_VIEWS:
            # Coverage is what the edges need; after the minimum, only views
            # that reach somewhere new are worth the extra solving time.
            return None
        self.views.append(BoardView(corners, (float(centre[0]), float(centre[1])), size))
        np.add.at(self._cells, (cells[:, 1], cells[:, 0]), 1)
        return f"view {len(self.views)}" + (f", {new_cells} new area(s)" if new_cells else "")

    def _cells_of(self, corners: np.ndarray) -> np.ndarray:
        gx = np.clip((corners[:, 0] / self.width * self.GRID[0]).astype(int), 0, self.GRID[0] - 1)
        gy = np.clip((corners[:, 1] / self.height * self.GRID[1]).astype(int), 0, self.GRID[1] - 1)
        return np.unique(np.column_stack([gx, gy]), axis=0)

    @property
    def coverage(self) -> float:
        return float((self._cells > 0).mean())

    def missing_areas(self) -> list[str]:
        """Plain-language parts of the picture the board has not reached yet."""
        names = {(0, 0): "top left", (self.GRID[0] - 1, 0): "top right",
                 (0, self.GRID[1] - 1): "bottom left",
                 (self.GRID[0] - 1, self.GRID[1] - 1): "bottom right"}
        out = [name for (x, y), name in names.items() if self._cells[y, x] == 0]
        if self._cells[:, 0].sum() == 0:
            out.append("left edge")
        if self._cells[:, -1].sum() == 0:
            out.append("right edge")
        return out

    def calibrate(self, square_m: float = 0.025) -> LensModel:
        return calibrate(self.views, self.pattern, self.width, self.height,
                         square_m=square_m, coverage=self.coverage)


def find_board(image: np.ndarray, pattern: tuple[int, int]) -> Optional[np.ndarray]:
    """Inner corners of a checkerboard (columns x rows of *inner* corners), or None."""
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # A cheap look at a small copy first: most frames have no board, or a
    # blurred one, and the accurate detector is slow on a Raspberry Pi.
    # (The classic detector's FAST_CHECK was tried for this and missed half the
    # boards the accurate one finds; the sector-based detector on a small
    # copy is both quick and reliable.)
    scale = min(1.0, 640.0 / gray.shape[1])
    if scale < 1:
        small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        found, _ = cv2.findChessboardCornersSB(small, pattern,
                                               flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            return None
    found, corners = cv2.findChessboardCornersSB(
        gray, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY)
    if not found:
        return None
    corners = corners.reshape(-1, 2).astype(np.float64)
    if hasattr(cv2, "estimateChessboardSharpness"):
        sharpness = cv2.estimateChessboardSharpness(gray, pattern, corners.reshape(-1, 1, 2))
        # Average edge width in pixels; motion blur while the board is moving
        # widens it, and a blurred view drags the fit off.
        if sharpness[0][0] > 4.0:
            return None
    return corners


def calibrate(views: Sequence[BoardView], pattern: tuple[int, int], width: int, height: int,
              *, square_m: float = 0.025, coverage: float = float("nan")) -> LensModel:
    """Fit a camera model to checkerboard views, and check it on views it has not seen.

    Two models are tried: the standard one (three radial terms) and the
    rational one (six), which follows a 100-degree lens further out but can
    also bend itself to fit the boards and go wrong in between them. Each is
    judged by how well it predicts boards held out of its fit; the rational
    model is only used if it predicts clearly better. A low error on the
    boards a model was fitted to proves little; the held-out error is the one
    that says whether it will be right on a walker.
    """
    import cv2

    if len(views) < MIN_VIEWS:
        raise CalibrationError(
            f"only {len(views)} usable checkerboard views; at least {MIN_VIEWS} are "
            "needed, spread across the whole picture")
    board = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    board[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m

    def solve(chosen, flags):
        obj = [board] * len(chosen)
        img = [v.corners.astype(np.float32).reshape(-1, 1, 2) for v in chosen]
        rms, matrix, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj, img, (width, height), None, None, flags=flags)
        errors = []
        for o, i, r, t in zip(obj, img, rvecs, tvecs):
            proj, _ = cv2.projectPoints(o, r, t, matrix, dist)
            errors.append(float(np.sqrt(np.mean(np.sum((proj - i) ** 2, axis=2)))))
        return rms, matrix, dist, np.array(errors)

    def held_out(chosen, flags, folds=4) -> float:
        """Median reprojection error on views left out of the fit."""
        order = np.arange(len(chosen))
        errors = []
        for k in range(folds):
            test = order[k::folds]
            train = [chosen[i] for i in order if i not in set(test)]
            if len(train) < MIN_VIEWS - 2:
                continue
            _, matrix, dist, _ = solve(train, flags)
            for i in test:
                corners = chosen[i].corners.astype(np.float32).reshape(-1, 1, 2)
                ok, r, t = cv2.solvePnP(board, corners, matrix, dist)
                if not ok:
                    errors.append(np.inf)
                    continue
                proj, _ = cv2.projectPoints(board, r, t, matrix, dist)
                errors.append(float(np.sqrt(np.mean(np.sum((proj - corners) ** 2, axis=2)))))
        return float(np.median(errors)) if errors else float("nan")

    views = list(views)
    _, _, _, errors = solve(views, 0)
    # One misdetected board (corners assigned in the wrong order, say) can pull
    # the whole model. Drop clear outliers before anything else.
    keep = errors <= max(3 * float(np.median(errors)), 0.5)
    if not keep.all() and keep.sum() >= MIN_VIEWS:
        views = [v for v, k in zip(views, keep) if k]

    candidates = {0: held_out(views, 0)}
    if len(views) >= 15:
        candidates[cv2.CALIB_RATIONAL_MODEL] = held_out(views, cv2.CALIB_RATIONAL_MODEL)
    flags = 0
    if candidates.get(cv2.CALIB_RATIONAL_MODEL, np.inf) < 0.9 * candidates[0]:
        flags = cv2.CALIB_RATIONAL_MODEL
    rms, matrix, dist, _ = solve(views, flags)
    return LensModel(width=int(width), height=int(height), camera_matrix=matrix,
                     dist_coeffs=dist.ravel(), rms_px=float(rms), n_views=len(views),
                     coverage=float(coverage), held_out_px=candidates[flags],
                     notes="rational model" if flags else "standard model")


def quality_problems(model: LensModel) -> list[str]:
    """Reasons not to trust a model, in words someone at the camera can act on."""
    problems = []
    error = model.error_px
    if not np.isfinite(error) or error > GOOD_RMS_PX:
        problems.append(f"the fit is loose ({error:.2f} px on boards it did not see; under "
                        f"{GOOD_RMS_PX:g} is good): hold the board flat and still in each "
                        "position, and tilt it in some views")
    if np.isfinite(model.coverage) and model.coverage < MIN_COVERAGE:
        problems.append(f"the board only reached {model.coverage:.0%} of the picture: "
                        "move it right into the corners and along the edges")
    return problems


def row_bow_px(corners: np.ndarray, pattern: tuple[int, int]) -> float:
    """Largest distance of a board corner from the straight line through its row's ends.

    A checkerboard's rows are straight, so on a distortion-free picture this
    is near zero; through a wide lens the rows near the edges bow outwards.
    """
    rows = np.asarray(corners, dtype=float).reshape(pattern[1], pattern[0], 2)
    worst = 0.0
    for row in rows:
        a, b = row[0], row[-1]
        direction = (b - a) / (np.linalg.norm(b - a) or 1.0)
        offset = row - a
        d = np.abs(offset[:, 0] * direction[1] - offset[:, 1] * direction[0])
        worst = max(worst, float(d.max()))
    return worst


def straightness(model: LensModel, views: Iterable[BoardView],
                 pattern: tuple[int, int]) -> tuple[float, float]:
    """Median row bow before and after correction, in pixels."""
    before, after = [], []
    for view in views:
        fixed = model.undistort_px(view.corners, model.width, model.height)
        if np.isfinite(fixed).all():
            before.append(row_bow_px(view.corners, pattern))
            after.append(row_bow_px(fixed, pattern))
    if not before:
        return float("nan"), float("nan")
    return float(np.median(before)), float(np.median(after))


def _num(value: float):
    return None if value is None or not np.isfinite(value) else round(float(value), 4)
