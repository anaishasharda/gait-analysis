"""Frames that actually contain the walk being judged.

Motion-triggered clips include pre-roll and an 8-second tail.  Empty-room
frames before entry and after exit must not dilute pose detection, framing or
person-coherence measurements.
"""
from __future__ import annotations

import numpy as np


def active_frame_mask(n_frames: int, *, cycles=None, passes=None,
                      segments=None, detected=None) -> np.ndarray:
    mask = np.zeros(int(n_frames), dtype=bool)
    for walk_pass in passes or []:
        start = max(0, int(walk_pass.start_frame))
        stop = min(mask.size, int(walk_pass.end_frame))
        if stop > start:
            mask[start:stop] = True
    if mask.any():
        return mask
    for start, stop in segments or []:
        start = max(0, int(start))
        stop = min(mask.size, int(stop))
        if stop > start:
            mask[start:stop] = True
    if mask.any():
        return mask
    if detected is not None:
        found = np.flatnonzero(np.asarray(detected, dtype=bool)[:mask.size])
        if found.size:
            mask[found[0]:found[-1] + 1] = True
            return mask
    valid_cycles = [c for c in (cycles or []) if getattr(c, "valid", False)]
    for cycle in valid_cycles or list(cycles or []):
        start = max(0, int(cycle.start_frame))
        stop = min(mask.size, int(cycle.end_frame) + 1)
        if stop > start:
            mask[start:stop] = True
    return mask
