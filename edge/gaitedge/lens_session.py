"""Measuring this camera's lens from a checkerboard waved in front of it.

One session serves both ways of doing it: ``gaitedge lens-calibrate`` (the
service stopped, progress printed) and the live view's calibration page (the
service running, progress on screen). Frames are searched for the board in a
background thread and dropped while it is busy, so the camera never waits.

The board's square size does not matter for lens correction -- distortion is
a property of angles, not distances -- so a board printed at any scale works,
as long as it is flat. Glue it to card.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Optional

import numpy as np

#: Inner corners of the board ``gaitedge checkerboard`` prints (10 x 7 squares).
DEFAULT_PATTERN = (9, 6)
#: Enough views for the rational model; collecting stops here.
TARGET_VIEWS = 30


class LensSession:
    def __init__(self, width: int, height: int, pattern=DEFAULT_PATTERN):
        from gaitscreen.calibration.lens import BoardCollector

        self.collector = BoardCollector(tuple(pattern), width, height, max_views=TARGET_VIEWS)
        self.pattern = tuple(pattern)
        self.started = time.monotonic()
        self.last_corners: Optional[np.ndarray] = None   # for drawing on the live view
        self.last_seen = 0.0
        self.message = "Hold the checkerboard up to the camera."
        self._queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, name="lens", daemon=True)
        self._thread.start()

    # -- frames --------------------------------------------------------------
    def offer(self, image: np.ndarray) -> None:
        """Hand over a frame if the detector is free; never blocks."""
        try:
            self._queue.put_nowait(image)
        except queue.Full:
            pass

    def _work(self) -> None:
        from gaitscreen.calibration.lens import find_board

        while not self._stop.is_set():
            try:
                image = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            corners = find_board(image, self.pattern)
            with self._lock:
                self.last_corners = corners
                if corners is None:
                    continue
                self.last_seen = time.monotonic()
                kept = self.collector.feed(None, corners)
                if kept:
                    self.message = f"Kept {kept}."

    # -- progress ------------------------------------------------------------
    def status(self) -> dict:
        with self._lock:
            views = len(self.collector.views)
            coverage = self.collector.coverage
            missing = self.collector.missing_areas()
            seen = time.monotonic() - self.last_seen < 1.0
        from gaitscreen.calibration.lens import MIN_COVERAGE, MIN_VIEWS

        if views >= MIN_VIEWS and coverage >= MIN_COVERAGE and not missing:
            hint = "Enough views. Finish, or add a few more tilted ones."
        elif missing:
            hint = "Move the board to: " + ", ".join(missing) + "."
        elif views < MIN_VIEWS:
            hint = "Keep moving: different places, nearer and further, tilted."
        else:
            hint = "Reach further into the edges of the picture."
        return {"views": views, "needed": MIN_VIEWS, "coverage": round(coverage, 2),
                "missing": missing, "board_visible": seen, "hint": hint,
                "message": self.message,
                "ready": views >= MIN_VIEWS,
                "seconds": round(time.monotonic() - self.started)}

    def finish(self):
        """Stop collecting and fit the lens; returns ``(model, problems, bow)``."""
        from gaitscreen.calibration.lens import quality_problems, straightness

        self._stop.set()
        self._thread.join(timeout=5)
        with self._lock:
            model = self.collector.calibrate()
            bow = straightness(model, self.collector.views, self.pattern)
        return model, quality_problems(model), bow

    def cancel(self) -> None:
        self._stop.set()


def draw_board(image: np.ndarray, corners: Optional[np.ndarray], scale: float) -> None:
    """Mark a detected board on a (downscaled) live-view frame, in place."""
    import cv2

    if corners is None:
        return
    pts = (corners * scale).astype(np.int32)
    for p in pts:
        cv2.circle(image, tuple(int(v) for v in p), 3, (60, 200, 120), -1, cv2.LINE_AA)


def checkerboard_png(path, *, squares=(10, 7), dpi=300, square_mm=25.0) -> None:
    """A printable board: 10 x 7 squares of 25 mm on A4 (fits with margins)."""
    import cv2

    px = int(round(square_mm / 25.4 * dpi))
    a4 = (int(297 / 25.4 * dpi), int(210 / 25.4 * dpi))     # landscape width, height
    board = (np.indices((squares[1], squares[0])).sum(0) % 2 == 0).astype(np.uint8) * 255
    board = np.kron(255 - board, np.ones((px, px), np.uint8))
    page = np.full((a4[1], a4[0]), 255, np.uint8)
    y0, x0 = (a4[1] - board.shape[0]) // 2, (a4[0] - board.shape[1]) // 2
    page[y0:y0 + board.shape[0], x0:x0 + board.shape[1]] = board
    cv2.putText(page, f"gaitedge lens board: {squares[0]}x{squares[1]} squares. Print at 100%, "
                "glue flat to card.", (x0, max(40, y0 - 30)), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                0, 2, cv2.LINE_AA)
    cv2.imwrite(str(path), page)
