"""Firebase (Firestore) for records, Cloudinary for replay videos.

The device talks to both over plain HTTPS, so the only new package is
``google-auth`` (to turn the Firebase service-account key into an access
token). The browser dashboard never holds a secret: it signs staff in with
Firebase Auth and reads what the Firestore rules allow
(``dashboard/firestore.rules``).

Firestore layout, one tree per device::

    devices/{device}                 status: health, queue, disk, recording,
                                     written every ``cloud.status_s``
    devices/{device}/walks/{job id}  one analysed walk: summary, measures,
                                     feedback, and the replay's Cloudinary URL
    devices/{device}/commands/{id}   actions requested from the dashboard;
                                     the device runs them and writes back
                                     ``status``, ``result`` and ``output``
    facilities/{facility}/people/{group}
                                     staff-facing summary for one group a
                                     person confirmed on a device: baseline,
                                     recent medians and walk counts

What is NOT uploaded: the raw clip, face embeddings and body-proportion
signatures (``identity`` in ``result.json``), and the gait event list. A walk
carries only a pseudonymous ``person_group_id`` after its group is confirmed
on the device. The
replay that is uploaded has everything outside the walking area blacked out
when ``record.blackout_outside_motion_region`` is on.

Cloudinary delivery URLs are public to anyone who has them. Each replay gets
an unguessable name, and the URL is only stored in Firestore, where the rules
let signed-in staff read it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from .person_groups import PersonAssignments, is_baseline_eligible, is_provisional, person_summary
from .settings import Settings
from .spool import Job

log = logging.getLogger("gaitedge")

FIRESTORE = "https://firestore.googleapis.com/v1"
CLOUDINARY = "https://api.cloudinary.com/v1_1"
SCOPES = ["https://www.googleapis.com/auth/datastore"]

#: Top-level result.json sections copied into the walk record. Everything
#: else -- identity (biometric), events (large), raw notes beyond a cap -- stays
#: on the device.
_WALK_SECTIONS = ("summary", "metrics", "unavailable", "caveats", "cards", "flags",
                  "recording_feedback", "walk_zone", "recorded", "algo_version")
_MAX_NOTES = 40


class CloudError(RuntimeError):
    """A cloud call failed. Always retried: a walk is never dropped for it."""


# --------------------------------------------------------------------------
# Firestore values
# --------------------------------------------------------------------------
def to_value(value: Any, *, _in_array: bool = False) -> dict:
    """A Python value as a Firestore REST ``Value``.

    Firestore cannot hold an array directly inside an array, so an inner list
    becomes ``{"items": [...]}``. NaN and infinity become null.
    """
    if value is None:
        return {"nullValue": None}
    if isinstance(value, bool):
        return {"booleanValue": value}
    if isinstance(value, int):
        return {"integerValue": str(value)}
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return {"nullValue": None}
        return {"doubleValue": value}
    if isinstance(value, datetime):
        return {"timestampValue": _rfc3339(value)}
    if isinstance(value, dict):
        return {"mapValue": {"fields": {str(k): to_value(v) for k, v in value.items()
                                        if str(k)}}}
    if isinstance(value, (list, tuple)):
        if _in_array:
            return to_value({"items": list(value)})
        return {"arrayValue": {"values": [to_value(v, _in_array=True) for v in value]}}
    return {"stringValue": str(value)}


def from_value(value: dict) -> Any:
    """A Firestore REST ``Value`` as a Python value (timestamps stay strings)."""
    if "nullValue" in value:
        return None
    for key in ("booleanValue", "stringValue", "timestampValue", "referenceValue"):
        if key in value:
            return value[key]
    if "integerValue" in value:
        return int(value["integerValue"])
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "mapValue" in value:
        return {k: from_value(v) for k, v in
                (value["mapValue"].get("fields") or {}).items()}
    if "arrayValue" in value:
        return [from_value(v) for v in value["arrayValue"].get("values") or []]
    return None


def to_fields(data: dict) -> dict:
    return {str(k): to_value(v) for k, v in data.items()}


def from_document(doc: dict) -> dict:
    out = {k: from_value(v) for k, v in (doc.get("fields") or {}).items()}
    out["_name"] = doc.get("name")
    out["_id"] = (doc.get("name") or "").rsplit("/", 1)[-1]
    return out


def _rfc3339(moment: datetime) -> str:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_time(text: Optional[str]) -> Optional[datetime]:
    """An ISO time from job.json (``+0530`` style) or Firestore (``Z``)."""
    if not text:
        return None
    text = str(text).strip().replace("Z", "+00:00")
    if len(text) > 5 and text[-5] in "+-" and text[-3] != ":":
        text = text[:-2] + ":" + text[-2:]   # +0530 -> +05:30
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------
# Firestore
# --------------------------------------------------------------------------
class Firestore:
    """The few Firestore REST calls the device needs."""

    def __init__(self, project_id: str, token: Callable[[], str], session=None,
                 timeout_s: float = 30.0):
        import requests

        self.project_id = project_id
        self._token = token
        self.session = session or requests.Session()
        self.timeout_s = timeout_s
        self.base = f"{FIRESTORE}/projects/{project_id}/databases/(default)/documents"

    def _call(self, method: str, url: str, **kwargs):
        import requests

        headers = {"Authorization": f"Bearer {self._token()}"}
        try:
            response = self.session.request(method, url, headers=headers,
                                            timeout=self.timeout_s, **kwargs)
        except requests.RequestException as exc:
            raise CloudError(f"firestore unreachable: {exc}") from exc
        if response.status_code == 404 and method in ("GET", "DELETE"):
            return None
        if not response.ok:
            raise CloudError(f"firestore {method} answered {response.status_code}: "
                             f"{response.text[:300]}")
        return response.json() if response.content else {}

    def set(self, path: str, data: dict) -> None:
        """Create or replace a whole document."""
        self._call("PATCH", f"{self.base}/{path}", json={"fields": to_fields(data)})

    def update(self, path: str, data: dict) -> None:
        """Change only the given top-level fields of an existing document."""
        params = [("updateMask.fieldPaths", key) for key in data]
        params.append(("currentDocument.exists", "true"))
        self._call("PATCH", f"{self.base}/{path}", params=params,
                   json={"fields": to_fields(data)})

    def get(self, path: str) -> Optional[dict]:
        doc = self._call("GET", f"{self.base}/{path}")
        return from_document(doc) if doc else None

    def delete(self, path: str) -> None:
        self._call("DELETE", f"{self.base}/{path}")

    def list(self, collection_path: str, *, fields: Iterable[str] = (),
             page_size: int = 300) -> list[dict]:
        out, token = [], None
        while True:
            params = [("pageSize", str(page_size))]
            params += [("mask.fieldPaths", f) for f in fields]
            if token:
                params.append(("pageToken", token))
            reply = self._call("GET", f"{self.base}/{collection_path}", params=params) or {}
            out += [from_document(d) for d in reply.get("documents") or []]
            token = reply.get("nextPageToken")
            if not token:
                return out

    def where_equal(self, parent: str, collection: str, field: str, value: Any,
                    limit: int = 20) -> list[dict]:
        query = {"structuredQuery": {
            "from": [{"collectionId": collection}],
            "where": {"fieldFilter": {"field": {"fieldPath": field}, "op": "EQUAL",
                                      "value": to_value(value)}},
            "limit": limit}}
        reply = self._call("POST", f"{self.base}/{parent}:runQuery", json=query) or []
        return [from_document(r["document"]) for r in reply if r.get("document")]


def service_account_token(path: str | Path) -> tuple[str, Callable[[], str]]:
    """``(project id, token function)`` from a Firebase service-account key."""
    from google.auth.transport.requests import Request
    from google.oauth2 import service_account

    path = Path(path)
    info = json.loads(path.read_text(encoding="utf-8"))
    credentials = service_account.Credentials.from_service_account_info(info, scopes=SCOPES)
    lock = threading.Lock()

    def token() -> str:
        with lock:
            if not credentials.valid:
                try:
                    credentials.refresh(Request())
                except Exception as exc:  # noqa: BLE001 - network or clock problem
                    raise CloudError(f"could not get a Firebase access token: {exc}") from exc
            return credentials.token

    return info.get("project_id", ""), token


# --------------------------------------------------------------------------
# Cloudinary
# --------------------------------------------------------------------------
def cloudinary_signature(params: dict, api_secret: str) -> str:
    """Cloudinary's request signature: sorted ``k=v`` joined by ``&``, plus secret."""
    signed = "&".join(f"{k}={params[k]}" for k in sorted(params)
                      if k not in ("file", "api_key", "resource_type", "cloud_name")
                      and params[k] not in (None, ""))
    return hashlib.sha1((signed + api_secret).encode("utf-8")).hexdigest()


class Cloudinary:
    def __init__(self, cloud_name: str, api_key: str, api_secret: str, session=None,
                 timeout_s: float = 300.0):
        import requests

        self.cloud_name, self.api_key, self.api_secret = cloud_name, api_key, api_secret
        self.session = session or requests.Session()
        self.timeout_s = timeout_s

    def _signed(self, params: dict) -> dict:
        params = {**params, "timestamp": str(int(time.time()))}
        params["signature"] = cloudinary_signature(params, self.api_secret)
        params["api_key"] = self.api_key
        return params

    def _post(self, endpoint: str, data: dict, files=None) -> dict:
        import requests

        try:
            response = self.session.post(f"{CLOUDINARY}/{self.cloud_name}/{endpoint}",
                                         data=data, files=files, timeout=self.timeout_s)
        except requests.RequestException as exc:
            raise CloudError(f"cloudinary unreachable: {exc}") from exc
        if not response.ok:
            raise CloudError(f"cloudinary answered {response.status_code}: "
                             f"{response.text[:300]}")
        return response.json()

    def upload_video(self, path: Path, public_id: str) -> dict:
        data = self._signed({"public_id": public_id, "overwrite": "true",
                             "invalidate": "true"})
        with open(path, "rb") as fh:
            return self._post("video/upload", data, files={"file": (path.name, fh, "video/mp4")})

    def delete_video(self, public_id: str) -> bool:
        """True when gone (deleted now, or already not there)."""
        reply = self._post("video/destroy", self._signed(
            {"public_id": public_id, "invalidate": "true"}))
        return reply.get("result") in ("ok", "not found")

    def delete_prefix(self, prefix: str) -> int:
        """Delete every video whose name starts with ``prefix``; returns the count."""
        import requests

        url = f"{CLOUDINARY}/{self.cloud_name}/resources/video/upload"
        deleted, cursor = 0, None
        for _ in range(50):                      # 1000 per call; 50 000 is plenty
            params = {"prefix": prefix, "invalidate": "true"}
            if cursor:
                params["next_cursor"] = cursor
            try:
                response = self.session.delete(url, params=params, timeout=self.timeout_s,
                                               auth=(self.api_key, self.api_secret))
            except requests.RequestException as exc:
                raise CloudError(f"cloudinary unreachable: {exc}") from exc
            if not response.ok:
                raise CloudError(f"cloudinary answered {response.status_code}: "
                                 f"{response.text[:300]}")
            reply = response.json()
            deleted += sum(1 for v in (reply.get("deleted") or {}).values() if v == "deleted")
            cursor = reply.get("next_cursor")
            if not cursor:
                break
        return deleted

    def ping(self) -> bool:
        import requests

        try:
            response = self.session.get(f"{CLOUDINARY}/{self.cloud_name}/ping",
                                        auth=(self.api_key, self.api_secret), timeout=30)
        except requests.RequestException as exc:
            raise CloudError(f"cloudinary unreachable: {exc}") from exc
        if not response.ok:
            raise CloudError(f"cloudinary answered {response.status_code}: "
                             f"{response.text[:200]}")
        return True


# --------------------------------------------------------------------------
# What a walk looks like in the cloud
# --------------------------------------------------------------------------
def walk_document(job: Job, result: dict, settings: Settings,
                  video: Optional[dict], assignment: Optional[dict] = None) -> dict:
    """The Firestore record of one analysed walk. No biometric data."""
    data = job.data
    created = parse_time(data.get("created_at")) or datetime.now(timezone.utc)
    assignment = assignment or {}
    group_id = assignment.get("person_group_id")
    doc = {
        "id": job.id,
        "device_id": settings.device_id,
        "facility_id": settings["cloud.facility_id"],
        "person_group_id": group_id,
        "person_id": group_id,
        "grouping_status": assignment.get("grouping_status") or "unassigned",
        "grouping_confidence": assignment.get("grouping_confidence"),
        "grouping_reason": assignment.get("grouping_reason") or "group not confirmed on device",
        "site": settings["device.site"] or "",
        "created_at": created,
        "created_at_local": data.get("created_at"),
        "duration_s": data.get("duration_s"),
        "trigger": data.get("trigger"),
        "dropped_frames": data.get("dropped_frames"),
        "analysis_s": data.get("analysis_s"),
        "geometry": ((result.get("processing") or {}).get("geometry")) or None,
        "notes": list(result.get("notes") or [])[:_MAX_NOTES],
        "video": video,
        "synced_at": datetime.now(timezone.utc),
    }
    for key in _WALK_SECTIONS:
        if key in result:
            doc[key] = result[key]
    doc["baseline_eligible"] = is_baseline_eligible(doc)
    doc["provisional"] = is_provisional(doc)
    return doc


# --------------------------------------------------------------------------
# The device's cloud connection
# --------------------------------------------------------------------------
class CloudSync:
    """Everything the device sends to, and reads from, Firebase and Cloudinary."""

    def __init__(self, settings: Settings, *, firestore: Optional[Firestore] = None,
                 cloudinary: Optional[Cloudinary] = None):
        self.settings = settings
        self.device_id = settings.device_id
        if firestore is None:
            project, token = service_account_token(settings["cloud.service_account_file"])
            firestore = Firestore(settings["cloud.firebase_project_id"] or project, token)
        self.firestore = firestore
        if cloudinary is None and settings["cloud.cloudinary.cloud_name"]:
            cloudinary = Cloudinary(settings["cloud.cloudinary.cloud_name"],
                                    str(settings["cloud.cloudinary.api_key"]),
                                    str(settings["cloud.cloudinary.api_secret"]))
        self.cloudinary = cloudinary
        self.folder = str(settings["cloud.cloudinary.folder"] or "gaitedge").strip("/")
        self.facility_id = str(settings["cloud.facility_id"])
        self.assignments = PersonAssignments(settings.root)
        self._deletions_path = settings.root / "cloud_deletions.json"
        self._lock = threading.Lock()
        self.last_ok_at: Optional[float] = None
        self.last_error: Optional[str] = None

    # -- paths -------------------------------------------------------------
    @property
    def device_path(self) -> str:
        return f"devices/{self.device_id}"

    def walk_path(self, walk_id: str) -> str:
        return f"{self.device_path}/walks/{walk_id}"

    @property
    def people_path(self) -> str:
        return f"facilities/{self.facility_id}/people"

    def person_path(self, group_id: str) -> str:
        return f"{self.people_path}/{group_id}"

    def video_prefix(self) -> str:
        return f"{self.folder}/{self.device_id}/"

    # -- walks -------------------------------------------------------------
    def sync_walk(self, job: Job) -> dict:
        """Upload one analysed walk's replay and record. Returns what to keep."""
        result = json.loads((job.dir / "result.json").read_text(encoding="utf-8"))
        cloud = dict(job.data.get("cloud") or {})
        video = cloud.get("video")
        overlay = job.dir / "overlay.mp4"
        if video is None and self.cloudinary is not None and overlay.is_file() \
                and self.settings["cloud.upload_video"]:
            public_id = cloud.get("public_id") or (
                f"{self.video_prefix()}{job.id}-{secrets.token_hex(6)}")
            # Remember the name before uploading: a retry after a lost reply
            # overwrites the same video instead of leaving an orphan.
            cloud["public_id"] = public_id
            job.data["cloud"] = cloud
            job.save()
            reply = self.cloudinary.upload_video(overlay, public_id)
            playable = (result.get("overlay") or {}).get("browser_playable", True)
            video = {"url": reply.get("secure_url"), "public_id": reply.get("public_id"),
                     "bytes": reply.get("bytes"), "duration_s": reply.get("duration"),
                     "browser_playable": bool(playable)}
            cloud["video"] = video
            job.data["cloud"] = cloud
            job.save()
        assignment = self.assignments.assignment_for(job.id)
        self.firestore.set(self.walk_path(job.id),
                           walk_document(job, result, self.settings, video, assignment))
        self.sync_people()
        cloud["synced_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._ok()
        return cloud

    def sync_people(self) -> int:
        """Rebuild staff-facing person summaries from confirmed-group walks.

        Pilot scale: read this facility's device walk records and group by
        the pseudonymous id already on each walk. No identity data is read
        from the device or written to Firestore. Name/room entered on the
        device while faces are visible sync here; a newer dashboard
        correction is preserved instead of being overwritten.
        """
        devices = self.firestore.list("devices", fields=["facility_id", "device_id"])
        device_ids = []
        for device in devices:
            device_id = device.get("device_id") or device.get("_id")
            if device_id == self.device_id or device.get("facility_id") == self.facility_id:
                if device_id and device_id not in device_ids:
                    device_ids.append(str(device_id))
        if self.device_id not in device_ids:
            device_ids.append(self.device_id)

        grouped: dict[str, list[dict]] = {}
        fields = ["id", "device_id", "facility_id", "person_group_id", "created_at",
                  "created_at_local", "summary", "metrics", "walk_zone",
                  "baseline_eligible", "provisional"]
        for device_id in device_ids:
            for walk in self.firestore.list(f"devices/{device_id}/walks", fields=fields):
                group_id = walk.get("person_group_id")
                if not group_id:
                    continue
                if walk.get("facility_id") not in (None, self.facility_id):
                    continue
                walk.setdefault("device_id", device_id)
                grouped.setdefault(str(group_id), []).append(walk)

        existing = {doc["_id"]: doc for doc in self.firestore.list(self.people_path)}
        local_groups = self.assignments.groups()
        for group_id, walks in grouped.items():
            summary = person_summary(self.facility_id, group_id, walks,
                                     existing.get(group_id),
                                     local_group=local_groups.get(group_id))
            self.firestore.set(self.person_path(group_id), summary)
        for group_id in existing:
            if group_id not in grouped:
                self.firestore.delete(self.person_path(group_id))
        self._ok()
        return len(grouped)

    def delete_walk(self, walk_id: str, public_id: Optional[str] = None) -> None:
        """Remove one walk's replay and record from the cloud."""
        if public_id is None:
            doc = self.firestore.get(self.walk_path(walk_id))
            public_id = ((doc or {}).get("video") or {}).get("public_id")
        if public_id and self.cloudinary is not None:
            self.cloudinary.delete_video(public_id)
        self.firestore.delete(self.walk_path(walk_id))
        self.sync_people()
        self._ok()

    def delete_all_walks(self) -> int:
        """Remove every walk of this device from the cloud; returns how many records."""
        docs = self.firestore.list(f"{self.device_path}/walks", fields=["id"])
        if self.cloudinary is not None:
            self.cloudinary.delete_prefix(self.video_prefix())
        for doc in docs:
            self.firestore.delete(self.walk_path(doc["_id"]))
        self.sync_people()
        self._ok()
        return len(docs)

    # -- deletions that must survive being offline -------------------------
    def queue_deletion(self, walk_id: Optional[str], public_id: Optional[str] = None,
                       *, everything: bool = False) -> None:
        with self._lock:
            pending = self._load_deletions()
            if everything:
                pending = [{"all": True, "queued_at": time.time()}]
            elif not any(p.get("all") for p in pending):
                pending.append({"walk_id": walk_id, "public_id": public_id,
                                "queued_at": time.time()})
            self._save_deletions(pending)

    def pending_deletions(self) -> int:
        with self._lock:
            return len(self._load_deletions())

    def process_deletions(self) -> int:
        """Carry out queued cloud deletions; returns how many were done."""
        with self._lock:
            pending = self._load_deletions()
        done = 0
        for item in pending:
            if item.get("all"):
                self.delete_all_walks()
            else:
                self.delete_walk(item["walk_id"], item.get("public_id"))
            done += 1
            with self._lock:
                remaining = [p for p in self._load_deletions() if p != item]
                self._save_deletions(remaining)
        return done

    def _load_deletions(self) -> list:
        try:
            data = json.loads(self._deletions_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, ValueError):
            return []

    def _save_deletions(self, items: list) -> None:
        tmp = self._deletions_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(items), encoding="utf-8")
        tmp.replace(self._deletions_path)

    # -- status and commands -----------------------------------------------
    def push_status(self, status: dict) -> None:
        self.firestore.set(self.device_path, {
            **status, "device_id": self.device_id,
            "facility_id": self.facility_id,
            "site": self.settings["device.site"] or "",
            "last_seen": datetime.now(timezone.utc)})
        self._ok()

    def pending_commands(self) -> list[dict]:
        commands = self.firestore.where_equal(self.device_path, "commands",
                                              "status", "pending")
        commands.sort(key=lambda c: str(c.get("created_at") or ""))
        self._ok()
        return commands

    def finish_command(self, command_id: str, status: str, *, result: str = "",
                       output: Optional[str] = None) -> None:
        data = {"status": status, "result": result[:2000],
                "finished_at": datetime.now(timezone.utc)}
        if output is not None:
            data["output"] = output[-50_000:]
        self.firestore.update(f"{self.device_path}/commands/{command_id}", data)

    def start_command(self, command_id: str) -> None:
        self.firestore.update(f"{self.device_path}/commands/{command_id}",
                              {"status": "running",
                               "started_at": datetime.now(timezone.utc)})

    # -- bookkeeping -------------------------------------------------------
    def _ok(self) -> None:
        self.last_ok_at = time.time()
        self.last_error = None

    def failed(self, exc: Exception) -> None:
        self.last_error = str(exc)[:300]

