"""Lens correction and floor calibration, against cameras with known geometry.

Every test builds a camera whose distortion or floor plane is known exactly,
then checks the calibration recovers it -- and, for speed, that correcting the
lens actually removes the error a wide lens introduces.
"""
from dataclasses import replace

import numpy as np
import pytest

from gaitscreen.calibration.floor import FloorSetup
from gaitscreen.calibration.lens import (BoardCollector, BoardView, LensModel, calibrate,
                                         quality_problems, row_bow_px, straightness)
from gaitscreen.calibration.model import Calibration, CalibrationError
from gaitscreen.pipeline import analyse_extraction, extraction_from_raw
from fixtures.extraction import STATIC_CAMERA
from fixtures.synthetic import synthetic_walk

W, H = 1280, 720
PATTERN = (9, 6)
SQUARE = 0.025


def _wide_lens() -> LensModel:
    """Roughly a Pi Camera Module 3 Wide: ~100 degrees across, strong barrel."""
    fx = (W / 2) / np.tan(np.radians(50))
    matrix = np.array([[fx, 0, W / 2 + 6], [0, fx, H / 2 - 4], [0, 0, 1]], float)
    # Coefficients chosen so the curve keeps rising out past the picture's
    # corners, as a real lens's must: every pixel is somewhere in the world.
    return LensModel(W, H, matrix, np.array([-0.20, 0.03, 0.0005, -0.0003, 0.0]))


def _board_views(lens: LensModel, n=30, noise=0.1, seed=3) -> list[BoardView]:
    """Checkerboard corners as the lens would see them, spread over the picture."""
    import cv2

    rng = np.random.default_rng(seed)
    board = np.zeros((PATTERN[0] * PATTERN[1], 3))
    board[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQUARE
    board -= board.mean(axis=0)
    views = []
    while len(views) < n:
        # Near and far, and right out to the edges: the calibration is only
        # trustworthy where the board has been.
        z = rng.uniform(0.35, 0.9)
        # Aimed at a point in the *picture*: through a wide lens the picture's
        # edges are much further out than a distortion-free frame's.
        target = lens.undistort_px(rng.uniform([0.0, 0.0], [1.0, 1.0]) * (W, H), W, H)[0]
        ray = np.linalg.inv(lens.camera_matrix) @ np.array([*target, 1.0])
        rvec = rng.uniform(-0.45, 0.45, 3) * (1, 1, 0.3)
        px, _ = cv2.projectPoints(board, rvec, ray * z, lens.camera_matrix, lens.dist_coeffs)
        px = px.reshape(-1, 2) + rng.normal(0, noise, (len(board), 2))
        if (px < 2).any() or (px[:, 0] > W - 2).any() or (px[:, 1] > H - 2).any():
            continue
        views.append(BoardView(px, tuple(px.mean(axis=0)), float(np.ptp(px[:, 0]) / W)))
    return views


# -- lens --------------------------------------------------------------------------
def test_undistort_and_distort_are_inverses():
    lens = _wide_lens()
    pts = np.array([[5, 5], [640, 360], [1275, 700], [200, 600], [np.nan, 3]])
    back = lens.distort_px(lens.undistort_px(pts, W, H), W, H)
    assert np.allclose(back[:4], pts[:4], atol=0.05)
    assert np.isnan(back[4]).all(), "a missing landmark stays missing"


def test_calibration_recovers_a_known_wide_lens():
    import cv2

    truth = _wide_lens()
    views = _board_views(truth)
    model = calibrate(views, PATTERN, W, H, square_m=SQUARE, coverage=0.9)
    assert model.error_px < 0.3
    grid = np.stack(np.meshgrid(np.linspace(5, W - 5, 33), np.linspace(5, H - 5, 19)),
                    -1).reshape(-1, 2)
    hull = cv2.convexHull(np.vstack([v.corners for v in views]).astype(np.float32))
    inside = np.array([cv2.pointPolygonTest(hull, tuple(map(float, p)), False) >= 0
                       for p in grid])
    # Two equally right models can choose a focal length, centre and tilt a
    # little differently; their corrected pictures then differ by a
    # homography, which changes no measurement. What is left after removing
    # the best-fitting one is the real disagreement about the lens.
    ours, real = model.undistort_px(grid, W, H), truth.undistort_px(grid, W, H)
    ok = inside & np.isfinite(ours).all(axis=1) & np.isfinite(real).all(axis=1)
    h, _ = cv2.findHomography(ours[ok], real[ok], 0)
    mapped = cv2.perspectiveTransform(ours[ok].reshape(-1, 1, 2), h).reshape(-1, 2)
    error = np.linalg.norm(mapped - real[ok], axis=1)
    assert inside.mean() > 0.6           # a whole board cannot reach the very corners
    # A tenth of a pixel typically; up to ~1 px only at the very rim of where
    # the board reached (a pixel there is a few millimetres of floor).
    assert np.percentile(error, 95) < 0.5
    assert error.max() < 1.5
    assert np.median(error) < 0.2
    before, after = straightness(model, views, PATTERN)
    # Small boards bow under a pixel even uncorrected; corrected rows must be
    # straighter, and straight to within the corner-finding noise.
    assert after < before and after < 0.5
    assert quality_problems(model) == []


def test_a_misdetected_board_is_dropped():
    truth = _wide_lens()
    views = _board_views(truth, n=20)
    bad = views[0]
    # Two rows of corners mixed up: what a detector does on a blurred board.
    scrambled = bad.corners.reshape(PATTERN[1], PATTERN[0], 2)[[0, 4, 2, 3, 1, 5]]
    views[0] = BoardView(scrambled.reshape(-1, 2).copy(), bad.centre, bad.size)
    model = calibrate(views, PATTERN, W, H, square_m=SQUARE)
    assert model.n_views == 19 and model.rms_px < 0.3


def test_too_few_views_or_poor_coverage_is_refused_or_flagged():
    views = _board_views(_wide_lens(), n=8)
    with pytest.raises(CalibrationError, match="at least"):
        calibrate(views, PATTERN, W, H)
    model = calibrate(_board_views(_wide_lens(), n=14), PATTERN, W, H, coverage=0.4)
    assert any("corners" in p for p in quality_problems(model))


def test_board_collector_finds_boards_and_skips_repeats():
    import cv2

    tile = 40
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    board = np.kron((np.indices((rows, cols)).sum(0) % 2), np.ones((tile, tile))) * 255
    board = np.pad(board.astype(np.uint8), tile, constant_values=255)
    frame = np.full((H, W), 200, np.uint8)
    frame[150:150 + board.shape[0], 300:300 + board.shape[1]] = board
    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    collector = BoardCollector(PATTERN, W, H)
    assert collector.feed(frame) is not None
    assert collector.feed(frame) is None, "the same view twice adds nothing"
    assert collector.feed(np.full_like(frame, 128)) is None
    assert row_bow_px(collector.views[0].corners, PATTERN) < 0.5
    assert "top left" in collector.missing_areas()


def test_lens_model_round_trips_and_refuses_another_shape(tmp_path):
    lens = _wide_lens()
    lens.rms_px, lens.n_views = 0.31, 25
    loaded = LensModel.load(lens.save(tmp_path / "lens.json"))
    assert np.allclose(loaded.camera_matrix, lens.camera_matrix)
    assert np.allclose(loaded.undistort_px([[100, 100]], 1920, 1080),
                       lens.undistort_px([[100, 100]], 1920, 1080))
    with pytest.raises(CalibrationError, match="different shape"):
        lens.undistort_px([[1, 1]], 640, 480)


def test_lens_correction_removes_the_speed_error_of_a_wide_lens(cfg):
    """A walk through a wide lens, measured with a taped coverage length."""
    lens = _wide_lens()
    raw, truth = synthetic_walk(speed_px_s=110.0, n_strides=10)
    w, h = raw.video.width, raw.video.height
    pictured = lens.distort_px(raw.xy.reshape(-1, 2) * (w, h), w, h) / (w, h)
    raw_wide = replace(raw, xy=pictured.reshape(raw.xy.shape))

    # Tape at the edges of the picture, on the walking line (mid-height): the
    # true floor distance between them, as a person would measure it.
    edges = lens.undistort_px([[0, h / 2], [w, h / 2]], w, h)
    coverage = float(edges[1, 0] - edges[0, 0]) * truth.scale_m_per_px

    def speed(calibration, lens_model):
        extraction = extraction_from_raw(raw_wide, cfg, motion=STATIC_CAMERA,
                                         calibration=calibration, lens=lens_model)
        return analyse_extraction(extraction, cfg, user_id="u").metrics.gait_speed_mps

    naive = speed(Calibration.from_two_points("u", (0, 0), (w, 0), coverage, w, h), None)
    corrected = speed(Calibration.from_two_points("u", edges[0], edges[1], coverage, w, h),
                      lens)
    assert corrected == pytest.approx(truth.speed_m_s, rel=0.03)
    assert abs(naive - truth.speed_m_s) > 2 * abs(corrected - truth.speed_m_s)


# -- floor -------------------------------------------------------------------------
def _floor_camera(lens: LensModel | None = None):
    """A camera 2.2 m from the walking area, 1.1 m up, looking slightly down."""
    import cv2

    fx = 800.0
    matrix = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]])
    dist = np.zeros(5)
    if lens is not None:
        matrix, dist = lens.camera_matrix, lens.dist_coeffs
    tilt = np.radians(12)
    # World: x along the walk, y away from the camera, z up. Camera looks +y.
    rot = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    rot = cv2.Rodrigues(np.array([tilt, 0, 0]))[0] @ rot
    centre = np.array([1.5, -2.2, 1.1])
    rvec = cv2.Rodrigues(rot)[0]
    tvec = -rot @ centre

    def project(floor_xy):
        pts = np.column_stack([np.asarray(floor_xy, float), np.zeros(len(floor_xy))])
        px, _ = cv2.projectPoints(pts, rvec, tvec, matrix, dist)
        return px.reshape(-1, 2)
    return project


def test_floor_marks_give_true_distances_anywhere_on_the_floor():
    project = _floor_camera()
    marks = project([[0, 0], [3, 0], [3, 1.2], [0, 1.2]])
    setup = FloorSetup.from_pixels(marks, W, H, length_m=3, depth_m=1.2,
                                   diagonal_m=float(np.hypot(3, 1.2)))
    calibration = setup.calibration_for(W, H)
    # A step 0.6 m long, on the far edge of the strip and on the near one.
    for y in (0.1, 1.1):
        p = project([[1.0, y], [1.6, y]])
        assert calibration.distance_m(p[0], p[1]) == pytest.approx(0.6, abs=0.005)
    # The same marks serve another resolution of the same shape.
    assert setup.calibration_for(1920, 1080).distance_m(
        *(project([[1.0, 0.5], [1.6, 0.5]]) * 1.5)) == pytest.approx(0.6, abs=0.005)


def test_floor_marks_through_a_wide_lens_need_the_lens():
    lens = _wide_lens()
    project = _floor_camera(lens)
    marks = project([[0, 0], [3, 0], [3, 1.2], [0, 1.2]])
    step = project([[-0.3, 0.1], [0.3, 0.1]])     # near the edge of the picture
    with_lens = FloorSetup.from_pixels(marks, W, H, length_m=3, depth_m=1.2, lens=lens)
    fixed = lens.undistort_px(step, W, H)
    assert with_lens.calibration_for(W, H, lens=lens).distance_m(*fixed) == \
        pytest.approx(0.6, abs=0.01)
    plain = FloorSetup.from_pixels(marks, W, H, length_m=3, depth_m=1.2)
    assert abs(plain.calibration_for(W, H).distance_m(*step) - 0.6) > 0.02


def test_floor_grid_lands_on_the_marks():
    lens = _wide_lens()
    project = _floor_camera(lens)
    marks = project([[0, 0], [3, 0], [3, 1.2], [0, 1.2]])
    setup = FloorSetup.from_pixels(marks, W, H, length_m=3, depth_m=1.2, lens=lens)
    lines = setup.grid_lines(W, H, lens=lens, step_m=0.5)
    near_edge = [line for line in lines if np.allclose(line[[0, -1], 1], line[0, 1], atol=40)]
    corner_points = np.vstack(lines)
    for mark in marks:
        assert np.min(np.linalg.norm(corner_points - mark, axis=1)) < 1.0
    assert near_edge


@pytest.mark.parametrize("order, message", [
    ([1, 0, 2, 3], "order"),                 # A and B swapped
    ([0, 2, 1, 3], "cross over"),            # twisted
    ([3, 2, 1, 0], "near marks"),            # far side clicked first
])
def test_wrong_marks_are_refused(order, message):
    marks = _floor_camera()([[0, 0], [3, 0], [3, 1.2], [0, 1.2]])[order]
    with pytest.raises(CalibrationError, match=message):
        FloorSetup.from_pixels(marks, W, H, length_m=3, depth_m=1.2)


def test_a_rectangle_that_is_not_square_is_refused():
    marks = _floor_camera()([[0, 0], [3, 0], [3, 1.2], [0, 1.2]])
    with pytest.raises(CalibrationError, match="not a rectangle"):
        FloorSetup.from_pixels(marks, W, H, length_m=3, depth_m=1.2, diagonal_m=3.5)
    with pytest.raises(CalibrationError, match="metres"):
        FloorSetup.from_pixels(marks, W, H, length_m=300, depth_m=1.2)


def test_floor_setup_round_trips(tmp_path):
    marks = _floor_camera()([[0, 0], [3, 0], [3, 1.2], [0, 1.2]])
    setup = FloorSetup.from_pixels(marks, W, H, length_m=3, depth_m=1.2)
    loaded = FloorSetup.load(setup.save(tmp_path / "floor.json"))
    assert np.allclose(loaded.calibration_for(W, H).homography,
                       setup.calibration_for(W, H).homography)
    assert "diagonal" in loaded.notes


def test_web_setup_stores_floor_marks_and_reloads_them(tmp_path):
    from gaitscreen.calibration.setup import load_setup, save_floor_setup, save_setup
    from gaitscreen.storage.repository import SessionRepository

    project = _floor_camera()
    marks = project([[0, 0], [3, 0], [3, 1.2], [0, 1.2]])
    floor = FloorSetup.from_pixels(marks, W, H, length_m=3, depth_m=1.2, diagonal_m=3.23)
    with SessionRepository(tmp_path / "gait.db") as repo:
        save_setup(repo, 4.0)
        saved = save_floor_setup(repo, floor, notes="hallway B")
        setup = load_setup(repo)
        assert setup.coverage_m is None and "3 m x 1.2 m" in setup.describe()
        assert setup.floor.length_m == pytest.approx(3) and setup.floor.depth_m == pytest.approx(1.2)
        # A phone video at another resolution of the same shape still measures right.
        calibration = setup.calibration_for(1920, 1080)
        step = project([[1.0, 0.6], [1.6, 0.6]]) * 1.5
        assert calibration.distance_m(*step) == pytest.approx(0.6, abs=0.005)
        assert calibration.calibration_id == saved.calibration_id
        # And a coverage length saved later takes over again.
        save_setup(repo, 5.0)
        assert load_setup(repo).floor is None and load_setup(repo).coverage_m == 5.0
