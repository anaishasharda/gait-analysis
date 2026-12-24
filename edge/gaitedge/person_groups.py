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

BASELINE_REQUIRED_DAYS = 3
RECENT_WINDOW_DAYS = 14
RECENT_REQUIRED_DAYS = 3
# A day contributes to baseline/recent when good walks that day pool to
# enough strides. This avoids requiring four strides in one short hallway
# pass, while one two-stride provisional walk still cannot move baseline.
DAY_REQUIRED_STRIDES = 6
DAY_SINGLE_WALK_STRIDES = 4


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


def is_interrupted(walk: dict) -> bool:
    summary = walk.get("summary") or {}
    return bool(walk.get("interrupted") or summary.get("interrupted"))


def is_baseline_eligible(walk: dict) -> bool:
    summary = walk.get("summary") or {}
    if is_interrupted(walk):
        return False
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
    if is_interrupted(walk):
        return False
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


def _strides(walk: dict) -> int:
    try:
        return max(0, int((walk.get("summary") or {}).get("strides_valid") or 0))
    except (TypeError, ValueError):
        return 0


def is_measured(walk: dict) -> bool:
    """Good reported walk: eligible, or provisional with at least 2 strides."""
    summary = walk.get("summary") or {}
    return bool(
        not is_interrupted(walk)
        and summary.get("is_walk") is not False
        and not summary.get("low_confidence")
        and _strides(walk) >= 2
        and (_metric(walk, "gait_speed_mps") is not None
             or _metric(walk, "cadence_spm") is not None)
        and (is_baseline_eligible(walk) or is_provisional(walk))
    )


def _today_for_walks(walks: list[dict], now: datetime) -> str:
    """Current local date, using latest walk's UTC offset when available."""
    for walk in reversed(walks):
        local = str(walk.get("created_at_local") or "")
        # Format ends -0800 or +0530.
        if len(local) >= 5 and local[-5] in "+-" and local[-4:].isdigit():
            sign = 1 if local[-5] == "+" else -1
            offset = timedelta(hours=int(local[-4:-2]), minutes=int(local[-2:])) * sign
            return (now.astimezone(timezone.utc) + offset).date().isoformat()
    return now.astimezone(timezone.utc).date().isoformat()


def _daily_groups(walks: list[dict], today: str) -> list[dict]:
    """Group measured walks by local day and measurement period.

    Only completed days contribute to baseline/recent. Today's daily median
    is provisional/in-progress and updates as more walks sync.
    """
    groups: dict[tuple, dict] = {}
    for walk in walks:
        day = _walk_day(walk)
        if not day:
            continue
        key = (day, _period_key(walk))
        group = groups.setdefault(key, {
            "day": day, "key": _period_key(walk), "walks": [],
            "strides": 0, "max_strides": 0,
        })
        group["walks"].append(walk)
        group["strides"] += _strides(walk)
        group["max_strides"] = max(group["max_strides"], _strides(walk))
    result = sorted(groups.values(), key=lambda g: g["day"])
    for group in result:
        group["complete"] = group["day"] < today
        group["contributing"] = bool(
            group["complete"]
            and group["strides"] >= DAY_REQUIRED_STRIDES
            and (len(group["walks"]) >= 2
                 or group["max_strides"] >= DAY_SINGLE_WALK_STRIDES))
        for metric, field in (("gait_speed_mps", "speed"),
                              ("cadence_spm", "cadence")):
            values = [v for w in group["walks"]
                      if (v := _metric(w, metric)) is not None]
            group[field] = _median(values)
            group[field + "_min"], group[field + "_max"] = _range(values)
    return result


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
    measured = [w for w in ordered if is_measured(w)]
    daily = _daily_groups(measured, _today_for_walks(measured, now))

    # Baseline: first three contributing days in one measurement period.
    # A contributing day pools at least six good strides across walks, or
    # has one walk with at least four strides. Baseline value is median of
    # daily medians, so many walks on one unusual day get one vote.
    segment: list[dict] = []
    segment_key = None
    baseline_days_list: list[dict] = []
    for group in daily:
        if segment and group["key"] != segment_key:
            segment = []
        segment_key = group["key"]
        if group["contributing"]:
            segment.append(group)
            if len(segment) >= BASELINE_REQUIRED_DAYS:
                baseline_days_list = list(segment)
                break
    baseline_formed = bool(baseline_days_list)
    forming_days = baseline_days_list if baseline_formed else segment
    baseline_walks = [w for g in baseline_days_list for w in g["walks"]]
    forming_walks = [w for g in forming_days for w in g["walks"]]
    baseline_speeds = [g["speed"] for g in baseline_days_list if g["speed"] is not None]
    baseline_cadences = [g["cadence"] for g in baseline_days_list if g["cadence"] is not None]
    speed_min, speed_max = _range(baseline_speeds)
    cadence_min, cadence_max = _range(baseline_cadences)
    baseline = {
        "status": "formed" if baseline_formed else "forming",
        "eligible_walks": len(forming_walks),
        "contributing_days": len(forming_days),
        "distinct_days": len(forming_days),
        "required_days": BASELINE_REQUIRED_DAYS,
        "required_strides_per_day": DAY_REQUIRED_STRIDES,
        "total_strides": sum(g["strides"] for g in forming_days),
        "speed_mps_median": _median(baseline_speeds),
        "cadence_spm_median": _median(baseline_cadences),
        "speed_mps_min": speed_min,
        "speed_mps_max": speed_max,
        "cadence_spm_min": cadence_min,
        "cadence_spm_max": cadence_max,
        "measurement_hash": (forming_days[-1]["key"][0] if forming_days else None),
        "formed_at": (_iso(parse_walk_time(baseline_walks[-1].get("created_at")))
                      if baseline_formed and baseline_walks else None),
    }

    recent_day_groups: list[dict] = []
    if baseline_formed:
        baseline_day_keys = {(g["day"], g["key"]) for g in baseline_days_list}
        candidates = [g for g in daily
                      if g["contributing"]
                      and g["key"] == baseline_days_list[-1]["key"]
                      and (g["day"], g["key"]) not in baseline_day_keys
                      and g["day"] > baseline_days_list[-1]["day"]]
        if candidates:
            latest_day = parse_walk_time(candidates[-1]["day"])
            cutoff = latest_day - timedelta(days=RECENT_WINDOW_DAYS) if latest_day else None
            recent_day_groups = [g for g in candidates
                                 if cutoff is None
                                 or (parse_walk_time(g["day"]) or cutoff) >= cutoff]
    recent_walks = [w for g in recent_day_groups for w in g["walks"]]
    recent_ready = len(recent_day_groups) >= RECENT_REQUIRED_DAYS
    recent_speed = _median([g["speed"] for g in recent_day_groups
                            if g["speed"] is not None]) if recent_ready else None
    recent_cadence = _median([g["cadence"] for g in recent_day_groups
                              if g["cadence"] is not None]) if recent_ready else None
    recent = {
        "window_days": RECENT_WINDOW_DAYS,
        "eligible_walks": len(recent_walks),
        "contributing_days": len(recent_day_groups),
        "distinct_days": len(recent_day_groups),
        "required_days": RECENT_REQUIRED_DAYS,
        "required_strides_per_day": DAY_REQUIRED_STRIDES,
        "total_strides": sum(g["strides"] for g in recent_day_groups),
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
    last_usable = parse_walk_time(measured[-1].get("created_at")) if measured else None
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
        "usable_walk_count": sum(len(g["walks"]) for g in daily if g["contributing"]),
        "provisional_walk_count": len(provisional),
        "baseline": baseline,
        "recent": recent,
        "confidence": confidence,
        "open_alert_count": 0,
        "device_ids": sorted({str(w["device_id"]) for w in ordered if w.get("device_id")}),
        "updated_at": _iso(now),
    }
