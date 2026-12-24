"""Staff-confirmed person groups and their dashboard summaries.

The local people page suggests groups from face similarity. This module does
not match faces and does not decide who anyone is. It only records a group a
person has confirmed on the device, using walk ids, so cloud sync can attach
a stable pseudonymous ``person_group_id`` to those walks. Face pictures,
embeddings and body-proportion signatures never enter this file or the cloud
documents built from it.
"""
from __future__ import annotations

import json
import re
import secrets
import statistics
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

_WALK_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,200}$")
_GROUP_ID = re.compile(r"^grp_[A-Za-z0-9_.\-]{1,80}$")

BASELINE_REQUIRED_WALKS = 5
BASELINE_REQUIRED_DAYS = 3
RECENT_WINDOW_DAYS = 14
RECENT_REQUIRED_WALKS = 4
RECENT_REQUIRED_DAYS = 3


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: Optional[datetime]) -> Optional[str]:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds") if moment else None


def parse_walk_time(value) -> Optional[datetime]:
    """Parse a cloud walk timestamp (datetime, Firestore string or job string)."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    if len(text) > 5 and text[-5] in "+-" and text[-3] != ":":
        text = text[:-2] + ":" + text[-2:]
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


def _walk_day(walk: dict) -> Optional[str]:
    local = walk.get("created_at_local")
    if local:
        text = str(local)
        if len(text) >= 10:
            return text[:10]
    moment = parse_walk_time(walk.get("created_at"))
    return moment.date().isoformat() if moment else None


def _number(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _median(values: list[float]) -> Optional[float]:
    return round(float(statistics.median(values)), 4) if values else None


def _range(values: list[float]) -> tuple[Optional[float], Optional[float]]:
    return (round(min(values), 4), round(max(values), 4)) if values else (None, None)


def _metric(walk: dict, key: str) -> Optional[float]:
    return _number((walk.get("metrics") or {}).get(key))


def is_baseline_eligible(walk: dict) -> bool:
    summary = walk.get("summary") or {}
    if "baseline_eligible" in walk:
        eligible = bool(walk.get("baseline_eligible"))
    else:
        eligible = bool(summary.get("baseline_eligible"))
    return bool(
        eligible
        and summary.get("is_walk") is not False
        and not summary.get("low_confidence")
        and (_metric(walk, "gait_speed_mps") is not None
             or _metric(walk, "cadence_spm") is not None)
    )


def is_provisional(walk: dict) -> bool:
    if "provisional" in walk:
        return bool(walk.get("provisional"))
    summary = walk.get("summary") or {}
    if summary.get("is_walk") is False or summary.get("baseline_eligible"):
        return False
    if _metric(walk, "gait_speed_mps") is None and _metric(walk, "cadence_spm") is None:
        return False
    zone = walk.get("walk_zone") or {}
    required = zone.get("baseline_min_strides") or 4
    strides = summary.get("strides_valid")
    try:
        return strides is not None and int(strides) < int(required)
    except (TypeError, ValueError):
        return False


def _period_key(walk: dict) -> tuple:
    summary = walk.get("summary") or {}
    zone = walk.get("walk_zone") or {}
    device = summary.get("assistive_device") or "none"
    source = summary.get("assistive_device_source")
    if source == "heuristic" and device not in ("none", "possible"):
        device = "possible"
    return (zone.get("measurement_hash"), device)


class PersonAssignments:
    """Confirmed walk-id membership, stored only on the device."""

    def __init__(self, root: str | Path):
        self.path = Path(root) / "person_assignments.json"
        self._lock = threading.Lock()

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"version": 1, "groups": {}}
        groups = data.get("groups") if isinstance(data, dict) else None
        if not isinstance(groups, dict):
            return {"version": 1, "groups": {}}
        clean = {}
        for group_id, group in groups.items():
            if not _GROUP_ID.match(str(group_id)) or not isinstance(group, dict):
                continue
            walk_ids = [w for w in group.get("walk_ids") or []
                        if isinstance(w, str) and _WALK_ID.match(w)]
            clean[str(group_id)] = {
                "walk_ids": list(dict.fromkeys(walk_ids)),
                "confirmed_at": group.get("confirmed_at"),
                "updated_at": group.get("updated_at"),
                "display_name": group.get("display_name") or None,
                "room": group.get("room") or None,
                "naming_updated_at": group.get("naming_updated_at"),
            }
        return {"version": 1, "groups": clean}

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.path)

    def groups(self) -> dict:
        with self._lock:
            return self._load()["groups"]

    def assignment_for(self, walk_id: str) -> Optional[dict]:
        for group_id, group in self.groups().items():
            if walk_id in group["walk_ids"]:
                return {"person_group_id": group_id,
                        "grouping_status": "confirmed",
                        "grouping_confidence": None,
                        "grouping_reason": "confirmed on device"}
        return None

    def confirm(self, walk_ids, display_name=None, room=None) -> tuple[str, bool]:
        """Record a human-confirmed group. Returns ``(group_id, created)``.

        Confirming more walks for the same group extends it. A walk already
        confirmed in a different group is a correction, not a confirmation,
        so it is rejected here and left for the grouping-correction slice.
        """
        if not isinstance(walk_ids, (list, tuple)) or not walk_ids:
            raise ValueError("no walk ids given")
        ids = []
        for walk_id in walk_ids:
            if not isinstance(walk_id, str) or not _WALK_ID.match(walk_id):
                raise ValueError("not a walk id")
            if walk_id not in ids:
                ids.append(walk_id)
        if len(ids) > 500:
            raise ValueError("too many walk ids (500 at most)")
        for label, value, limit in (("display name", display_name, 100),
                                    ("room", room, 50)):
            if value is not None and (not isinstance(value, str)
                                      or len(value.strip()) > limit):
                raise ValueError(f"{label} must be text of at most {limit} characters")

        with self._lock:
            data = self._load()
            groups = data["groups"]
            overlaps = [gid for gid, group in groups.items()
                        if set(ids) & set(group["walk_ids"])]
            if len(overlaps) > 1:
                raise ValueError(
                    "these walks are already confirmed in different groups; "
                    "merge or move them before confirming again")
            now = _iso(_now())
            if overlaps:
                group_id = overlaps[0]
                group = groups[group_id]
                group["walk_ids"] = list(dict.fromkeys(group["walk_ids"] + ids))
                group["updated_at"] = now
                created = False
            else:
                group_id = "grp_" + secrets.token_hex(8)
                group = {"walk_ids": ids, "confirmed_at": now,
                         "updated_at": now, "display_name": None,
                         "room": None, "naming_updated_at": None}
                groups[group_id] = group
                created = True
            if display_name is not None or room is not None:
                if display_name is not None:
                    group["display_name"] = display_name.strip() or None
                if room is not None:
                    group["room"] = room.strip() or None
                group["naming_updated_at"] = now
            self._save(data)
            return group_id, created

    def remove_walks(self, walk_ids) -> None:
        ids = set(walk_ids or [])
        if not ids:
            return
        with self._lock:
            data = self._load()
            changed = False
            for group_id in list(data["groups"]):
                group = data["groups"][group_id]
                kept = [w for w in group["walk_ids"] if w not in ids]
                if kept != group["walk_ids"]:
                    changed = True
                    group["walk_ids"] = kept
                    group["updated_at"] = _iso(_now())
                if not kept:
                    del data["groups"][group_id]
            if changed:
                self._save(data)

    def clear(self) -> None:
        with self._lock:
            if self.path.exists():
                self._save({"version": 1, "groups": {}})


def person_summary(facility_id: str, group_id: str, walks: list[dict],
                   existing: Optional[dict] = None,
                   now: Optional[datetime] = None,
                   local_group: Optional[dict] = None) -> dict:
    """Dashboard summary for one confirmed group, from cloud walk records."""
    existing = existing or {}
    now = now or _now()
    ordered = sorted(walks, key=lambda w: parse_walk_time(w.get("created_at"))
                     or datetime.min.replace(tzinfo=timezone.utc))
    eligible = [w for w in ordered if is_baseline_eligible(w)]
    provisional = [w for w in ordered if is_provisional(w)]

    # Baseline: first segment, in one measurement period, reaching the
    # walk/day rule. Once formed it freezes; later walks are recent data,
    # so decline cannot quietly become the new baseline.
    segment: list[dict] = []
    segment_key = None
    baseline_walks: list[dict] = []
    for walk in eligible:
        key = _period_key(walk)
        if segment and key != segment_key:
            segment = []
        segment_key = key
        segment.append(walk)
        days = {_walk_day(w) for w in segment if _walk_day(w)}
        if len(segment) >= BASELINE_REQUIRED_WALKS and len(days) >= BASELINE_REQUIRED_DAYS:
            baseline_walks = list(segment)
            break
    baseline_formed = bool(baseline_walks)
    forming = segment if not baseline_formed else baseline_walks
    baseline_days = {_walk_day(w) for w in forming if _walk_day(w)}
    baseline_speeds = [v for w in baseline_walks
                       if (v := _metric(w, "gait_speed_mps")) is not None]
    baseline_cadences = [v for w in baseline_walks
                         if (v := _metric(w, "cadence_spm")) is not None]
    speed_min, speed_max = _range(baseline_speeds)
    cadence_min, cadence_max = _range(baseline_cadences)
    baseline = {
        "status": "formed" if baseline_formed else "forming",
        "eligible_walks": len(forming),
        "required_walks": BASELINE_REQUIRED_WALKS,
        "distinct_days": len(baseline_days),
        "required_days": BASELINE_REQUIRED_DAYS,
        "speed_mps_median": _median(baseline_speeds),
        "cadence_spm_median": _median(baseline_cadences),
        "speed_mps_min": speed_min,
        "speed_mps_max": speed_max,
        "cadence_spm_min": cadence_min,
        "cadence_spm_max": cadence_max,
        "measurement_hash": (_period_key(forming[-1])[0] if forming else None),
        "formed_at": (_iso(parse_walk_time(baseline_walks[-1].get("created_at")))
                      if baseline_formed else None),
    }

    recent_walks: list[dict] = []
    if baseline_formed and eligible:
        baseline_ids = {w.get("_id") or w.get("id") for w in baseline_walks}
        latest = parse_walk_time(eligible[-1].get("created_at"))
        cutoff = latest - timedelta(days=RECENT_WINDOW_DAYS) if latest else None
        for walk in eligible:
            if (walk.get("_id") or walk.get("id")) in baseline_ids:
                continue
            if _period_key(walk) != _period_key(baseline_walks[-1]):
                continue
            moment = parse_walk_time(walk.get("created_at"))
            if cutoff and moment and moment >= cutoff:
                recent_walks.append(walk)
    recent_days = {_walk_day(w) for w in recent_walks if _walk_day(w)}
    recent_ready = (len(recent_walks) >= RECENT_REQUIRED_WALKS
                    and len(recent_days) >= RECENT_REQUIRED_DAYS)
    recent_speeds = [v for w in recent_walks
                     if (v := _metric(w, "gait_speed_mps")) is not None] if recent_ready else []
    recent_cadences = [v for w in recent_walks
                       if (v := _metric(w, "cadence_spm")) is not None] if recent_ready else []
    recent_speed = _median(recent_speeds)
    recent_cadence = _median(recent_cadences)
    recent = {
        "window_days": RECENT_WINDOW_DAYS,
        "eligible_walks": len(recent_walks),
        "distinct_days": len(recent_days),
        "required_walks": RECENT_REQUIRED_WALKS,
        "required_days": RECENT_REQUIRED_DAYS,
        "speed_mps_median": recent_speed,
        "cadence_spm_median": recent_cadence,
        "speed_change_mps": (round(recent_speed - baseline["speed_mps_median"], 4)
                             if recent_speed is not None
                             and baseline["speed_mps_median"] is not None else None),
        "cadence_change_spm": (round(recent_cadence - baseline["cadence_spm_median"], 4)
                               if recent_cadence is not None
                               and baseline["cadence_spm_median"] is not None else None),
    }

    first_seen = parse_walk_time(ordered[0].get("created_at")) if ordered else None
    last_seen = parse_walk_time(ordered[-1].get("created_at")) if ordered else None
    last_usable = parse_walk_time(eligible[-1].get("created_at")) if eligible else None
    stale = bool(last_usable and now - last_usable > timedelta(days=RECENT_WINDOW_DAYS))
    if baseline_formed and recent_ready and not stale:
        confidence = "high"
    elif baseline_formed and recent_ready:
        confidence = "medium"
    else:
        confidence = "low"

    local_group = local_group or {}
    local_named_at = parse_walk_time(local_group.get("naming_updated_at"))
    cloud_named_at = parse_walk_time(existing.get("naming_updated_at"))
    use_local_naming = bool(local_named_at and
                            (cloud_named_at is None or local_named_at >= cloud_named_at))
    if use_local_naming:
        display_name = local_group.get("display_name") or None
        room = local_group.get("room") or None
        naming_updated_at = _iso(local_named_at)
        naming_source = "device"
    else:
        display_name = existing.get("display_name") or None
        room = existing.get("room") or None
        naming_updated_at = _iso(cloud_named_at)
        naming_source = existing.get("naming_source") or ("dashboard" if display_name or room else None)
    return {
        "facility_id": facility_id,
        "person_group_id": group_id,
        "display_name": display_name,
        "room": room,
        "naming_updated_at": naming_updated_at,
        "naming_source": naming_source,
        "status": "named" if display_name else "unnamed",
        "grouping_status": "confirmed",
        "first_seen_at": _iso(first_seen),
        "last_seen_at": _iso(last_seen),
        "last_usable_walk_at": _iso(last_usable),
        "walk_count": len(ordered),
        "usable_walk_count": len(eligible),
        "provisional_walk_count": len(provisional),
        "baseline": baseline,
        "recent": recent,
        "confidence": confidence,
        "open_alert_count": 0,
        "device_ids": sorted({str(w["device_id"]) for w in ordered if w.get("device_id")}),
        "updated_at": _iso(now),
    }
