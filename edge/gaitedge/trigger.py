"""Deciding when a walk starts and stops.

The device cannot afford to run pose estimation on every frame just to notice
that someone has walked in -- on a Pi 5 that alone would take most of the CPU
the recorder needs. So the trigger is deliberately crude: background
subtraction on a thumbnail about 160 pixels wide, which costs well under a
millisecond a frame.

Crude is acceptable because the trigger is not the judge. It only has to avoid
*missing* walks; a false start (a door, a shadow, someone stopping to chat) is
caught later, when the analysis finds no gait in the clip and the clip is
discarded. So it errs towards recording, and keeps a pre-roll buffer so the
first steps are not lost to the few frames it takes to be sure.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

log = logging.getLogger("gaitedge")


@dataclass
class TriggerEvent:
    kind: str                       # "start" | "frame" | "stop"
    frames: list                    # (image, t) to write with this event
    reason: str = ""


class MotionTrigger:
    """Background-subtraction start/stop with pre-roll."""

    def __init__(self, settings, fps: float, region_points=None):
        import cv2

        cfg = settings.data["trigger"]
        self.region_points = tuple(region_points or ())
        self.analysis_width = int(cfg["analysis_width"])
        self.min_moving = float(cfg["min_moving_frac"])
        self.lighting_change = float(cfg.get("lighting_change_frac", 0.35))
        self.lighting_brightness_jump = float(
            cfg.get("lighting_brightness_jump", 10.0))
        self.fps = float(fps)
        self.start_frames = int(cfg["start_frames"])
        self.stop_after = float(cfg["stop_after_s"])
        self.max_clip = float(cfg["max_clip_s"])
        self.warmup = float(cfg["warmup_s"])
        self.pre_roll_s = float(cfg["pre_roll_s"])
        self._pre_roll: deque = deque(
            maxlen=max(1, int(round(self.pre_roll_s * fps))))
        # Background model with a long memory: a person walking through moves
        # too fast to be absorbed into it, but slow lighting changes are.
        self._bg = self._new_background()
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._region_mask = None
        self._region_shape = None
        self._streak = 0
        self._recording = False
        self._clip_start: Optional[float] = None
        self._last_motion: Optional[float] = None
        self._first_t: Optional[float] = None
        self.last_moving_frac = 0.0
        self.last_outside_moving_frac: Optional[float] = None
        self.last_brightness: Optional[float] = None
        self.last_brightness_jump = 0.0
        # Auto-exposure ramps over several frames, so compare brightness
        # with about 0.75 s ago, not the previous frame. Each entry is
        # (whole picture, inside region, outside region, tile means).
        # Tile means catch a light that mainly brightens the marked region:
        # almost every part of the picture shifts the same way, even the
        # parts outside the region that change too little to count as motion.
        self._brightness_hist = deque(
            maxlen=max(2, int(round(self.fps * 0.75))))
        self.lighting_resets = 0
        self._lighting_hold_frames = 0
        self.possible_camera_bumps = 0
        self._last_bump_log_t: Optional[float] = None

    @property
    def recording(self) -> bool:
        return self._recording

    def _new_background(self):
        import cv2

        return cv2.createBackgroundSubtractorMOG2(
            history=int(self.fps * 20), varThreshold=32, detectShadows=False)

    def moving_fraction(self, image: np.ndarray) -> float:
        return self.moving_fractions(image)[0]

    def moving_fractions(self, image: np.ndarray) -> tuple[float, Optional[float]]:
        inside, outside, _small, _brightness, _in_b, _out_b, _tiles = \
            self._moving_fractions(image)
        return inside, outside

    def _moving_fractions(self, image: np.ndarray):
        """``(inside region, outside region)`` foreground shares.

        Outside is ``None`` when no region is marked. Measuring both is what
        separates a resident in the hallway from a light switching on: the
        resident changes the region, the light changes both sides at once.
        """
        import cv2

        height = int(round(image.shape[0] * self.analysis_width / image.shape[1]))
        small = cv2.resize(image, (self.analysis_width, max(1, height)),
                           interpolation=cv2.INTER_AREA)
        mask = self._bg.apply(small)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        if self.region_points:
            region = self._mask_for(mask.shape)
            inside = (float(np.count_nonzero(mask[region]))
                      / float(np.count_nonzero(region)))
            outside = (float(np.count_nonzero(mask[~region]))
                       / float(np.count_nonzero(~region)))
            return (inside, outside, small, float(np.mean(small)),
                    float(np.mean(small[region])),
                    float(np.mean(small[~region])), _tile_means(small))
        brightness = float(np.mean(small))
        return (float(np.count_nonzero(mask)) / mask.size, None, small,
                brightness, brightness, None, _tile_means(small))

    def _mask_for(self, shape):
        if self._region_shape != shape:
            import cv2

            height, width = shape
            points = np.array(
                [(round(x * (width - 1)), round(y * (height - 1)))
                 for x, y in self.region_points], dtype=np.int32)
            mask = np.zeros(shape, dtype=np.uint8)
            cv2.fillPoly(mask, [points], 1)
            self._region_mask = mask.astype(bool)
            self._region_shape = shape
        return self._region_mask

    def feed(self, image: np.ndarray, t: float) -> TriggerEvent:
        if self._first_t is None:
            self._first_t = t
        (frac, outside, small, brightness, inside_brightness,
         outside_brightness, tile_brightness) = self._moving_fractions(image)
        self.last_moving_frac = frac
        self.last_outside_moving_frac = outside
        if self._brightness_hist:
            ref, ref_inside, ref_outside, ref_tiles = self._brightness_hist[0]
        else:
            ref, ref_inside, ref_outside, ref_tiles = (
                brightness, inside_brightness, outside_brightness,
                tile_brightness)
        brightness_shift = brightness - ref
        brightness_jump = abs(brightness_shift)
        self.last_brightness_jump = brightness_jump
        self.last_brightness = brightness
        self._brightness_hist.append(
            (brightness, inside_brightness, outside_brightness,
             tile_brightness))
        heavy_everywhere = (
            frac >= self.lighting_change
            and (outside is None or outside >= self.lighting_change))
        # A light shifts brightness on both sides of the region in the same
        # direction by a similar amount. A dark-clothed person close to the
        # camera mainly shifts the parts they cover, so the two sides
        # usually disagree. Whole-picture mode has no sides to compare.
        same_direction = True
        if outside is not None and ref_outside is not None:
            inside_shift = inside_brightness - ref_inside
            outside_shift = outside_brightness - ref_outside
            smaller = min(abs(inside_shift), abs(outside_shift))
            larger = max(abs(inside_shift), abs(outside_shift))
            same_direction = (
                inside_shift * outside_shift > 0
                and smaller >= 0.5 * self.lighting_brightness_jump
                and larger > 0 and smaller >= 0.5 * larger)
        # A light may mainly illuminate the marked hallway while the area
        # outside it, perhaps a dark wall or plant, changes too little to be
        # heavy motion. It still shifts almost every tile the same way. A
        # close person shifts mainly the tiles they cover.
        tile_shifts = tile_brightness - ref_tiles
        tile_same_frac = float(np.mean(
            (tile_shifts * brightness_shift > 0)
            & (np.abs(tile_shifts) >= 2.0)))
        local_lighting = (
            frac >= self.lighting_change and tile_same_frac >= 0.85)
        if ((heavy_everywhere and same_direction) or local_lighting) \
                and brightness_jump >= self.lighting_brightness_jump:
            # Heavy change everywhere plus a whole-picture brightness jump
            # is a light switching or exposure jump. Heavy change alone is
            # not enough: a resident close to the camera can fill both sides
            # of the region, and missing that walk is the worse error.
            # Do not start, do not extend a clip, and relearn the background
            # from the new lighting. Warmup runs again from this frame.
            self._bg = self._new_background()
            self._bg.apply(small)  # seed it with the new lighting at once
            self._brightness_hist.clear()
            self._brightness_hist.append(
                (brightness, inside_brightness, outside_brightness,
                 tile_brightness))
            self._first_t = t
            self._streak = 0
            self._lighting_hold_frames = 0
            self._pre_roll.clear()
            self.lighting_resets += 1
            if self._recording:
                return TriggerEvent("frame", [(image, t)])
            return TriggerEvent("idle", [])
        if heavy_everywhere:
            # No brightness jump: probably a person close up, or the camera
            # was bumped. Treat it as motion below, but leave a trace. A
            # bump can also move the floor marks and motion region.
            self.possible_camera_bumps += 1
            if (self._last_bump_log_t is None
                    or t - self._last_bump_log_t >= 10.0):
                log.warning(
                    "heavy motion everywhere without a brightness jump "
                    "(inside %.0f%%, outside %s, brightness jump %.1f): "
                    "close person or possible camera bump; floor marks and "
                    "motion region may be off if the camera moved",
                    100 * frac,
                    "n/a" if outside is None else f"{100 * outside:.0f}%",
                    brightness_jump)
                self._last_bump_log_t = t
        moving = frac >= self.min_moving and (t - self._first_t) >= self.warmup

        if not self._recording:
            self._pre_roll.append((image, t))
            self._streak = self._streak + 1 if moving else 0
            if self._streak >= self.start_frames:
                # A fading light can look like broad motion before the full
                # lighting signature arrives: foreground crosses the motion
                # threshold while brightness has moved only a few levels.
                # Hold the start decision briefly while the signature is
                # forming. Pre-roll keeps buffering, so a real walk is not
                # lost if this turns out to be a person.
                lighting_suspect = (
                    frac >= 0.15 and tile_same_frac >= 0.60
                    and brightness_jump >= 3.0)
                hold_limit = int(round(
                    self.fps * min(1.0, max(0.0, self.pre_roll_s - 0.25))))
                if lighting_suspect and self._lighting_hold_frames < hold_limit:
                    self._lighting_hold_frames += 1
                    return TriggerEvent("idle", [])
                self._lighting_hold_frames = 0
                self._recording = True
                self._clip_start = self._pre_roll[0][1]
                self._last_motion = t
                frames = list(self._pre_roll)
                self._pre_roll.clear()
                return TriggerEvent("start", frames, "motion")
            return TriggerEvent("idle", [])

        if moving:
            self._last_motion = t
        if t - self._clip_start >= self.max_clip:
            return self._stop("maximum clip length reached")
        if t - self._last_motion >= self.stop_after:
            return self._stop("motion stopped")
        return TriggerEvent("frame", [(image, t)])

    def flush(self) -> Optional[TriggerEvent]:
        """End an open clip when the camera stops (shutdown, end of file)."""
        return self._stop("camera stopped") if self._recording else None

    def _stop(self, reason: str) -> TriggerEvent:
        self._recording = False
        self._streak = 0
        self._lighting_hold_frames = 0
        self._clip_start = None
        return TriggerEvent("stop", [], reason)


class ContinuousTrigger:
    """Fixed-length back-to-back clips, for a corridor with constant traffic."""

    def __init__(self, settings, fps: float):
        self.length = float(settings["trigger.max_clip_s"])
        self._start: Optional[float] = None

    def feed(self, image, t) -> TriggerEvent:
        if self._start is None:
            self._start = t
            return TriggerEvent("start", [(image, t)], "continuous")
        if t - self._start >= self.length:
            self._start = None
            return TriggerEvent("stop", [], "clip length reached")
        return TriggerEvent("frame", [(image, t)])

    def flush(self) -> Optional[TriggerEvent]:
        return TriggerEvent("stop", [], "camera stopped") if self._start else None


class ManualTrigger:
    """Never starts a clip by itself: the camera keeps running for the live
    view and calibration, and queued walks are still analysed and uploaded,
    but nothing new is recorded unless asked for (`gaitedge record`)."""

    last_moving_frac = None

    def __init__(self, settings=None, fps: float = 0.0):
        pass

    def feed(self, image, t) -> TriggerEvent:
        return TriggerEvent("idle", [])

    def flush(self) -> Optional[TriggerEvent]:
        return None


def make_trigger(settings, fps: float, region_points=None):
    mode = settings["trigger.mode"]
    if mode == "continuous":
        return ContinuousTrigger(settings, fps)
    if mode == "manual":
        return ManualTrigger(settings, fps)
    return MotionTrigger(settings, fps, region_points=region_points)


def _tile_means(small: np.ndarray) -> np.ndarray:
    """Mean brightness in an 8x4 grid, for the lighting signature."""
    gray = np.mean(small, axis=2)
    rows = np.array_split(gray, 4, axis=0)
    return np.array([
        float(np.mean(tile))
        for row in rows
        for tile in np.array_split(row, 8, axis=1)
    ])
