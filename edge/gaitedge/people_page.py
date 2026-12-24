"""The live view's **people** page: walks grouped by whose face is in them.

Each analysed walk already carries up to 8 face embeddings (``identity.faces``
in ``result.json``). This page groups walks whose faces look alike, so all the
walks of one person can be seen together. The groups are *suggestions*:

* nothing is named automatically and suggested groups are worked out afresh
  from the stored walks on every visit. A person can confirm one suggested
  group for the staff dashboard; only that group's walk ids and a
  pseudonymous group id are kept, in ``person_assignments.json``;
* how alike is "the same person" is a slider on the page, because how well
  faces from a corridor camera separate people depends on the site (small,
  side-on faces separate poorly).

Face pictures are cut from the walk's own clip at the time the face was
found, and only shown if the face found there matches the stored embedding,
so a picture is never of someone else in the frame. They are cached next to
the clip (``faces/``) and deleted with the walk.

All of it shows people's faces, so like the annotated replay it is served only
to the device itself (an SSH or VS Code tunnel counts) unless
``preview.allow_remote_changes`` is set.

* ``/people``                         the page
* ``/people/api/groups?strict=0.5``   groups (JSON)
* ``POST /people/confirm-group``      confirm walk ids for the dashboard
* ``/people/face/<walk id>/<n>.jpg``  face picture n of a walk
"""
from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .agent import Agent
    from .preview import Request

log = logging.getLogger("gaitedge.people")

_JOB_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,200}$")
#: Analysed walks: these have a result.json.
_ANALYSED = ("done", "upload")
DEFAULT_STRICT = 0.50
MIN_STRICT, MAX_STRICT = 0.30, 0.80
#: A face found in the clip must be at least this like the stored embedding
#: to be shown as that face (the same face in the same frame scores ~0.9).
SAME_FACE = 0.60
THUMB_PX = 160
#: The background picture maker waits this long after start-up.
WARM_START_S = 30.0


def routes(agent: "Agent") -> tuple[dict, dict]:
    page = _PeoplePage(agent)
    page.start_warmer()
    get = {"/people": page.html, "/people/": page.html}
    prefix = {"/people/api/": page.api, "/people/face/": page.face}
    return get, prefix


def post_routes(agent: "Agent") -> dict:
    def confirm_group(body: dict):
        try:
            result = agent.confirm_person_group(
                body.get("ids"),
                display_name=body.get("display_name") if "display_name" in body else None,
                room=body.get("room") if "room" in body else None)
        except (ValueError, LookupError) as exc:
            return _json(400, {"ok": False, "message": str(exc)})
        except RuntimeError as exc:
            return _json(409, {"ok": False, "message": str(exc)})
        except OSError as exc:
            return _json(409, {"ok": False, "message": (
                "The group was confirmed on this device, but its walk could "
                f"not be queued to sync: {exc}. Close any replay of this walk, "
                "wait a few seconds, and confirm the group again.")})
        return _json(200, {"ok": True, **result})

    return {"/people/confirm-group": confirm_group}


def _json(status: int, payload) -> tuple:
    return status, "application/json", json.dumps(payload, default=str).encode()


_REFUSED = (403, "text/plain", b"faces are only shown on the device itself "
                               b"(or set preview.allow_remote_changes)")


# --------------------------------------------------------------------------
def walk_similarity(embeddings: list[np.ndarray]) -> np.ndarray:
    """How alike the faces of each pair of walks are, as a symmetric matrix.

    For walks A and B: each face of A is matched to its closest face in B and
    the upper quartile of those scores is taken -- the same rule the matcher
    uses against a person's gallery (one lucky frame should not decide; profile
    frames match poorly even for the right person). The lower of the A->B and
    B->A scores is kept, so a walk with someone else briefly in it does not
    pull two people together.
    """
    n = len(embeddings)
    if n == 0:
        return np.zeros((0, 0))
    k = max(len(e) for e in embeddings)
    padded = np.zeros((n, k, embeddings[0].shape[1]))
    mask = np.zeros((n, k), bool)
    for i, e in enumerate(embeddings):
        padded[i, :len(e)] = e
        mask[i, :len(e)] = True
    sims = np.einsum("iad,jbd->iajb", padded, padded)
    sims = np.where(mask[None, None, :, :], sims, -np.inf)
    best = sims.max(axis=3)                                   # (i, face a, j)
    best = np.where(mask[:, :, None], best, np.nan)
    directed = np.nanpercentile(best, 75, axis=1)             # (i, j): i's faces vs j
    similarity = np.minimum(directed, directed.T)
    np.fill_diagonal(similarity, 1.0)
    return similarity


def group_walks(similarity: np.ndarray, strict: float) -> list[list[int]]:
    """Average-linkage groups: a walk joins a group only if it is, on
    average, at least ``strict`` alike to the walks already in it."""
    n = similarity.shape[0]
    if n == 0:
        return []
    if n == 1:
        return [[0]]
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    distance = np.clip(1.0 - (similarity + similarity.T) / 2.0, 0.0, 2.0)
    np.fill_diagonal(distance, 0.0)
    tree = linkage(squareform(distance, checks=False), method="average")
    labels = fcluster(tree, t=1.0 - strict, criterion="distance")
    groups: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), []).append(index)
    return sorted(groups.values(), key=len, reverse=True)


# --------------------------------------------------------------------------
class _PeoplePage:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.settings = agent.settings
        self.spool = agent.spool
        self._walk_cache: dict[Path, tuple[float, Optional[dict]]] = {}
        self._sim_cache: Optional[tuple[tuple, np.ndarray]] = None
        self._models = None
        self._thumb_lock = threading.Lock()   # one picture at a time: CPU is for walks

    def html(self):
        return 200, "text/html; charset=utf-8", PAGE.encode()

    # -- groups ----------------------------------------------------------------
    def api(self, request: "Request"):
        if not self._allowed(request):
            return _REFUSED
        if request.rest.strip("/") != "groups":
            return _json(404, {"error": "not found"})
        try:
            strict = float(request.query.get("strict", DEFAULT_STRICT))
        except ValueError:
            strict = DEFAULT_STRICT
        strict = min(MAX_STRICT, max(MIN_STRICT, strict))
        return _json(200, self.groups(strict))

    def groups(self, strict: float) -> dict:
        walks = self._walks()
        with_faces = [w for w in walks if w["embeddings"] is not None]
        without = [w for w in walks if w["embeddings"] is None]
        key = tuple((w["id"], w["mtime"]) for w in with_faces)
        if self._sim_cache and self._sim_cache[0] == key:
            similarity = self._sim_cache[1]
        else:
            similarity = walk_similarity([w["embeddings"] for w in with_faces])
            self._sim_cache = (key, similarity)

        confirmed = self.agent.person_assignments.groups()
        out = []
        for members in group_walks(similarity, strict):
            sub = similarity[np.ix_(members, members)]
            if len(members) > 1:
                # The walk most like the rest of its group shows the group.
                medoid = members[int(np.argmax(sub.sum(axis=1)))]
                cohesion = float(sub[np.triu_indices(len(members), 1)].mean())
            else:
                medoid, cohesion = members[0], None
            items = sorted((with_faces[i] for i in members),
                           key=lambda w: w["created_at"] or w["id"], reverse=True)
            others = [j for j in range(len(with_faces)) if j not in set(members)]
            nearest = None
            if others and len(members):
                # How close the nearest walk outside the group comes: a group
                # with a near neighbour may really be two groups of one person.
                nearest = float(similarity[np.ix_(members, others)].max())
            item_ids = {w["id"] for w in items}
            overlaps = [(gid, len(item_ids & set(group["walk_ids"])))
                        for gid, group in confirmed.items()
                        if item_ids & set(group["walk_ids"])]
            out.append({
                "id": with_faces[medoid]["id"],     # stable while its face is the best
                "cover": with_faces[medoid]["id"],
                "dashboard_group_id": overlaps[0][0] if len(overlaps) == 1 else None,
                "dashboard_display_name": (confirmed[overlaps[0][0]].get("display_name")
                                           if len(overlaps) == 1 else None),
                "dashboard_room": (confirmed[overlaps[0][0]].get("room")
                                   if len(overlaps) == 1 else None),
                "confirmed_walk_count": overlaps[0][1] if len(overlaps) == 1 else 0,
                "confirmed_conflict": len(overlaps) > 1,
                "size": len(members),
                "cohesion": round(cohesion, 3) if cohesion is not None else None,
                "nearest_outside": round(nearest, 3) if nearest is not None else None,
                "first": min((w["created_at"] or "") for w in items),
                "last": max((w["created_at"] or "") for w in items),
                "walks": [_public(w) for w in items],
            })
        return {
            "strict": strict, "default_strict": DEFAULT_STRICT,
            "range": [MIN_STRICT, MAX_STRICT],
            "walks_total": len(walks), "walks_with_faces": len(with_faces),
            "groups": out,
            "without_faces": [_public(w) for w in sorted(
                without, key=lambda w: w["created_at"] or w["id"], reverse=True)],
            "identity_mode": self.settings["processing.identity"],
        }

    def _walks(self) -> list[dict]:
        out = []
        seen = set()
        for state in _ANALYSED:
            for folder in sorted((self.spool.root / state).iterdir()):
                path = folder / "result.json"
                if not path.is_file():
                    continue
                seen.add(path)
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    continue
                hit = self._walk_cache.get(path)
                if hit is None or hit[0] != mtime:
                    hit = (mtime, _read_walk(folder, state))
                    self._walk_cache[path] = hit
                if hit[1] is not None:
                    out.append({**hit[1], "mtime": mtime, "state": state})
        for gone in set(self._walk_cache) - seen:
            del self._walk_cache[gone]
        return out

    # -- face pictures ---------------------------------------------------------
    def face(self, request: "Request"):
        if not self._allowed(request):
            return _REFUSED
        match = re.match(r"^([^/]+)/(\d)\.jpg$", request.rest.strip("/"))
        if not match or not _JOB_ID.match(match.group(1)):
            return 404, "text/plain", b"not found"
        folder = self._find(match.group(1))
        if folder is None:
            return 404, "text/plain", b"not found"
        index = int(match.group(2))
        cached = folder / "faces" / f"face_{index}.jpg"
        missing = folder / "faces" / f"face_{index}.none"
        if cached.is_file():
            return 200, "image/jpeg", cached.read_bytes(), {"Cache-Control": "max-age=86400"}
        if missing.exists():
            return 404, "text/plain", b"face not found in the clip"
        jpeg = self._ensure_thumb(folder, index)
        if jpeg is None:
            return 404, "text/plain", b"face not found in the clip"
        return 200, "image/jpeg", jpeg

    def _ensure_thumb(self, folder: Path, index: int) -> Optional[bytes]:
        """The cached picture, made (and cached, or marked not found) if needed."""
        cached = folder / "faces" / f"face_{index}.jpg"
        missing = folder / "faces" / f"face_{index}.none"
        with self._thumb_lock:
            if cached.is_file():  # made by another request while this one waited
                return cached.read_bytes()
            if missing.exists():
                return None
            try:
                jpeg = self._make_thumb(folder, index)
            except Exception:  # noqa: BLE001
                log.exception("face picture for %s failed", folder.name)
                jpeg = None
            _save(missing if jpeg is None else cached, jpeg or b"")
        return jpeg

    # -- making pictures ahead of time -----------------------------------------
    def start_warmer(self) -> None:
        """Make each walk's main face picture in the background, so the page
        does not wait for them. Low priority, and paused while recording."""
        stop = getattr(self.agent, "stop", None)
        if stop is None or self.settings["processing.identity"] == "off":
            return
        threading.Thread(target=self._warm, args=(stop,), name="face-pictures",
                         daemon=True).start()

    def _warm(self, stop: threading.Event) -> None:
        import os

        try:  # this thread only: walks and the camera come first
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 15)
        except (AttributeError, OSError):
            pass
        if stop.wait(WARM_START_S):
            return
        recording = getattr(self.agent, "recording", None)
        while not stop.is_set():
            todo = self._missing_main_pictures()
            for folder in todo:
                while recording is not None and recording.is_set() and not stop.is_set():
                    stop.wait(2.0)
                if stop.is_set():
                    return
                if folder.is_dir():
                    self._ensure_thumb(folder, 0)
            stop.wait(5.0 if todo else 60.0)

    def _missing_main_pictures(self) -> list[Path]:
        """Analysed walks with a face but no picture of it yet, newest first."""
        out = []
        for walk in self._walks():
            if walk["embeddings"] is None:
                continue
            folder = self.spool.root / walk["state"] / walk["id"]
            faces = folder / "faces"
            if not (faces / "face_0.jpg").exists() and not (faces / "face_0.none").exists():
                out.append(folder)
        return sorted(out, key=lambda f: f.name, reverse=True)

    def _make_thumb(self, folder: Path, index: int) -> Optional[bytes]:
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        faces = (result.get("identity") or {}).get("faces") or []
        if index >= len(faces) or not faces[index].get("embedding"):
            return None
        face = faces[index]
        video = next((folder / n for n in ("clip.mkv", "overlay.mp4")
                      if (folder / n).is_file()), None)
        if video is None:
            return None
        if face.get("box"):
            thumb = face_box_thumbnail(video, float(face.get("t") or 0.0), face["box"])
            if thumb is not None:
                return thumb
        return face_thumbnail(video, float(face.get("t") or 0.0),
                              np.asarray(face["embedding"], float), self._face_models(),
                              size_px=face.get("size_px"))

    def _face_models(self):
        if self._models is None:
            from gaitscreen.identity import load_models

            self._models = load_models(self.settings.analysis_config(), self.settings.root)
        return self._models

    # -- helpers ---------------------------------------------------------------
    def _allowed(self, request: "Request") -> bool:
        return request.local or bool(self.settings["preview.allow_remote_changes"])

    def _find(self, job_id: str) -> Optional[Path]:
        for state in _ANALYSED:
            folder = self.spool.root / state / job_id
            if folder.is_dir():
                return folder
        return None


def face_box_thumbnail(video: Path, t: float, box) -> Optional[bytes]:
    """Crop the face box recorded during analysis; no second face match.

    ``box`` is normalised x, y, width, height, so it works for both the
    original clip and the smaller overlay. Returns None for a malformed
    box or unreadable frame, letting the caller use the older matching
    thumbnail path for walks recorded before boxes were stored.
    """
    import cv2

    try:
        bx, by, bw, bh = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if bw <= 0 or bh <= 0 or bx < 0 or by < 0 or bx + bw > 1.01 or by + bh > 1.01:
        return None
    frames = _frames_near(video, t, count=1)
    if not frames:
        return None
    img = frames[0]
    h, w = img.shape[:2]
    x, y, fw, fh = bx * w, by * h, bw * w, bh * h
    side = 1.8 * max(fw, fh)
    cx, cy = x + fw / 2, y + fh / 2
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (THUMB_PX, int(round(THUMB_PX * crop.shape[0] / crop.shape[1]))),
                      interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def face_thumbnail(video: Path, t: float, embedding: np.ndarray, models,
                   size_px: Optional[float] = None) -> Optional[bytes]:
    """A square picture of the face at ``t`` s whose embedding matches.

    Tries the frames at and just after ``t`` at full size, then, if no clear
    match, enlarged: on the pilot clips that second pass found 2 of 12 faces
    even among faces 60+ px wide. Keeps the face most like ``embedding``;
    returns None unless that is clearly the same face.
    """
    import cv2

    frames = _frames_near(video, t, count=4)
    best = (-1.0, None, None)
    for zoom in (1.0, 2.0):
        for image in frames:
            img = image if zoom == 1.0 else cv2.resize(
                image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            for box in models.detect(img):
                similarity = float(models.embed(img, box) @ embedding)
                if similarity > best[0]:
                    best = (similarity, img, box)
            if best[0] >= 0.8:
                break
        if best[0] >= 0.8:
            break
    similarity, img, box = best
    if img is None or similarity < SAME_FACE:
        return None
    x, y, w, h = (float(v) for v in box[:4])
    side = 1.8 * max(w, h)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(img.shape[1], cx + side / 2)), int(min(img.shape[0], cy + side / 2))
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (THUMB_PX, int(round(THUMB_PX * crop.shape[0] / crop.shape[1]))),
                      interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def _frames_near(video: Path, t: float, count: int) -> list:
    """``count`` frames starting at ``t`` seconds (or just before)."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t - 0.05) * 1000.0)
        ok, image = cap.read()
        pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not ok or abs(pos - t) > 1.0:
            # Seeking is unreliable in a recording cut short: read from the start.
            cap.release()
            cap = cv2.VideoCapture(str(video))
            ok, image = cap.read()
            while ok and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 < t - 0.05:
                ok, image = cap.read()
        out = []
        while ok and len(out) < count:
            out.append(image)
            ok, image = cap.read()
        return out
    finally:
        cap.release()


def _read_walk(folder: Path, state: str) -> Optional[dict]:
    try:
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None   # unreadable (e.g. cut short by a power cut): left out
    try:
        job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        job = {}
    faces = [f for f in ((result.get("identity") or {}).get("faces") or [])
             if f.get("embedding")]
    embeddings = None
    if faces:
        e = np.asarray([f["embedding"] for f in faces], float)
        embeddings = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)
    summary = result.get("summary") or {}
    metrics = result.get("metrics") or {}
    return {
        "id": folder.name,
        "created_at": job.get("created_at"),
        "duration_s": job.get("duration_s"),
        "headline": summary.get("headline"), "tone": summary.get("tone"),
        "quality_score": summary.get("quality_score"),
        "strides_valid": summary.get("strides_valid"),
        "gait_speed_mps": metrics.get("gait_speed_mps"),
        "cadence_spm": metrics.get("cadence_spm"),
        "faces": [{"score": f.get("score"), "size_px": f.get("size_px"), "t": f.get("t")}
                  for f in faces],
        "has_overlay": (folder / "overlay.mp4").is_file(),
        "embeddings": embeddings,
    }


def _public(walk: dict) -> dict:
    return {k: v for k, v in walk.items() if k not in ("embeddings", "mtime")}


def _save(path: Path, data: bytes) -> None:
    try:
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    except OSError:
        pass  # a read-only folder: the picture is just made again next time


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>gaitedge people</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
  :root{--bg:#0e1a1f;--card:#13262d;--card2:#0b161a;--line:#24414b;--ink:#e8f0f2;--muted:#8aa3aa;
    --accent:#3fb6a8;--bad:#e06c5a;--warn:#e8a33d;--info:#6aa9e0}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 Inter,-apple-system,"Segoe UI",sans-serif}
  main{max-width:1300px;margin:0 auto;padding:1rem}
  a{color:var(--accent)}
  h1{font-size:1.4rem;margin:.3rem 0 1rem;display:flex;gap:1rem;align-items:baseline;flex-wrap:wrap}
  h1 a{font-size:.9rem;font-weight:400}
  h2{font-size:1.05rem;margin:0 0 .6rem}
  .card{background:var(--card);border-radius:12px;padding:1rem 1.2rem;margin-bottom:1rem}
  .muted{color:var(--muted)} .bad{color:var(--bad)} .warn{color:var(--warn)}
  .controls{display:flex;gap:1.2rem;align-items:center;flex-wrap:wrap}
  .controls input[type=range]{width:16rem;accent-color:var(--accent)}
  .controls label{color:var(--muted)}
  .stat{font-weight:700;color:var(--ink)}
  .people{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:.8rem}
  .person{background:var(--card);border-radius:12px;padding:.7rem;cursor:pointer;border:2px solid transparent}
  .person:hover{border-color:var(--line)} .person.sel{border-color:var(--accent)}
  .person .cover{width:100%;aspect-ratio:1;object-fit:cover;border-radius:8px;background:var(--card2);display:block}
  .person .name{font-weight:800;margin-top:.45rem} .person .meta{color:var(--muted);font-size:.8rem}
  .strip{display:flex;gap:3px;margin-top:.4rem;overflow:hidden}
  .strip img{width:34px;height:34px;object-fit:cover;border-radius:4px;background:var(--card2)}
  .faceph{display:flex;align-items:center;justify-content:center;color:var(--muted);font-size:.75rem}
  .pill{display:inline-block;padding:.08rem .55rem;border-radius:999px;font-size:.78rem;font-weight:700;background:var(--line);white-space:nowrap}
  .t-good{background:#16443d;color:#9fe3d5} .t-watch{background:#4a3d1c;color:#f3d38d}
  .t-attention{background:#5a2620;color:#ffc2b8} .t-insufficient{background:var(--line);color:var(--muted)}
  .scroll{overflow-x:auto}
  table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
  th{text-align:left;color:var(--muted);font-weight:600;font-size:.8rem;padding:.4rem .5rem;border-bottom:1px solid var(--line);white-space:nowrap}
  td{padding:.4rem .5rem;border-bottom:1px solid #1a3038;vertical-align:middle}
  td.num{text-align:right;white-space:nowrap}
  tr.walk{cursor:pointer} tr.walk:hover{background:#18303a}
  td img.f{width:44px;height:44px;object-fit:cover;border-radius:6px;background:var(--card2);display:block}
  .faces img{width:72px;height:72px;object-fit:cover;border-radius:6px;margin:0 4px 4px 0;background:var(--card2)}
  video{width:100%;max-width:820px;border-radius:8px;background:#000;display:block;margin:.4rem 0}
  .close{float:right;background:var(--line);color:var(--ink);border:0;border-radius:8px;padding:.3rem .7rem;cursor:pointer}
  .dangerbtn{background:#5a2620;color:#ffc2b8;border:0;border-radius:8px;padding:.45rem .8rem;cursor:pointer;font-weight:700}
  .namefields{display:flex;gap:1rem;flex-wrap:wrap;margin:.8rem 0}.namefields label{display:flex;flex-direction:column;gap:.25rem}.namefields input{padding:.45rem .6rem;border-radius:.4rem;border:1px solid #35525c;background:#102027;color:#e8f0f2}.confirmbtn{background:#16443d;color:#9fe3d5;border:0;border-radius:8px;padding:.45rem .8rem;cursor:pointer;font-weight:700}
  .confirmbtn:disabled{opacity:.55;cursor:default}
  .note{color:var(--muted);font-size:.83rem;margin:.5rem 0 0}
  .empty{color:var(--muted);padding:1rem 0}
  details summary{cursor:pointer;color:var(--muted)}
</style></head><body><main>
<h1><span>People</span><a href="/">live view</a><a href="/walks">walks</a><a href="/calibrate">calibrate</a>
  <span id="updated" class="muted" style="margin-left:auto;font-size:.8rem;font-weight:400"></span></h1>

<div class="card">
  <div class="controls">
    <label>Same person when faces are at least
      <input type="range" id="strict" min="0.30" max="0.80" step="0.01">
      <span id="strictVal" class="stat"></span> alike</label>
    <label><input type="checkbox" id="singles"> show people seen in one walk only</label>
  </div>
  <p class="note" id="summary"></p>
  <p class="note">Groups are suggestions from face similarity, worked out on this device from the walks it holds.
    Nobody is named automatically. Open a group and confirm it only after checking the faces: confirmation lets
    the staff dashboard show those walks together under a pseudonymous group id. Face pictures and embeddings stay
    on this device. Lower the slider if one person is split into several groups; raise it if different people are
    mixed together. Small or side-on faces match poorly, so expect some mistakes.</p>
</div>

<div id="detail"></div>
<div class="people" id="people"></div>
<div id="none" class="empty" hidden>No faces found in the stored walks yet.</div>

<div class="card" id="nofaceCard" hidden style="margin-top:1rem"><details><summary id="nofaceSum"></summary>
  <div class="scroll"><table><thead><tr><th>Recorded</th><th class="num">Length</th><th>Result</th></tr></thead>
  <tbody id="noface"></tbody></table></div></details></div>
</main>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let data=null, selected=decodeURIComponent(location.hash.slice(1))||null, timer=null;
let strict=parseFloat(new URLSearchParams(location.search).get('strict'))||null;

function dur(s){if(s==null)return'';s=Math.round(s);if(s<60)return s+' s';return Math.floor(s/60)+' min '+String(s%60).padStart(2,'0')+' s';}
function when(iso,short){if(!iso)return'';const d=new Date(iso.replace(/([+-]\d\d)(\d\d)$/,'$1:$2'));if(isNaN(d))return iso;
  const date=d.toLocaleDateString([], {day:'numeric',month:'short'});
  return short?date:date+' '+d.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});}
function faceFallback(img){const next=+img.dataset.faceIndex+1;
  if(next<+img.dataset.faceCount){img.dataset.faceIndex=next;
    img.src='/people/face/'+encodeURIComponent(img.dataset.walkId)+'/'+next+'.jpg';return;}
  img.replaceWith(Object.assign(document.createElement('div'),
    {className:(img.dataset.faceClass||'')+' faceph',textContent:'no picture'}));}
function face(id,i,cls,count,hide){return `<img class="${cls||''}" loading="lazy" alt="" src="/people/face/${encodeURIComponent(id)}/${i}.jpg"
  data-walk-id="${esc(id)}" data-face-index="${i}" data-face-count="${count||i+1}" data-face-class="${cls||''}"
  onerror="${hide?'this.remove()':'faceFallback(this)'}">`;}
function label(i){return 'Person '+(i+1);}

async function load(){
  const q=strict!=null?'?strict='+strict:'';
  try{const r=await fetch('/people/api/groups'+q,{cache:'no-store'});
    if(r.status===403){$('summary').innerHTML='<span class="bad">Faces are only shown on the device itself (or through a tunnel).</span>';return;}
    data=await r.json();}catch(e){$('updated').innerHTML='<span class="bad">service not reachable</span>';return;}
  if(strict==null){strict=data.strict;}
  $('strict').min=data.range[0];$('strict').max=data.range[1];$('strict').value=strict;
  $('strictVal').textContent=(+strict).toFixed(2);
  $('updated').textContent='updated '+new Date().toLocaleTimeString();
  render();
}

function visibleGroups(){return data.groups.map((g,i)=>({...g,index:i})).filter(g=>$('singles').checked||g.size>1);}

function render(){
  if(!data)return;
  const groups=visibleGroups(), multi=data.groups.filter(g=>g.size>1).length, singles=data.groups.length-multi;
  $('summary').innerHTML=`<span class="stat">${multi}</span> people seen in more than one walk, `+
    `<span class="stat">${singles}</span> seen once · ${data.walks_with_faces} of ${data.walks_total} analysed walks have a face`+
    (data.identity_mode!=='faces'?` · <span class="warn">face capture is off (processing.identity: ${esc(data.identity_mode)}), so new walks add no faces</span>`:'');
  $('none').hidden=data.groups.length>0;
  $('people').innerHTML=groups.map(g=>{
    const cover=g.walks.find(w=>w.id===g.cover)||g.walks[0];
    const others=g.walks.filter(w=>w.id!==g.cover).slice(0,5);
    return `<div class="person ${g.id===selected?'sel':''}" data-id="${esc(g.id)}">
      ${face(cover.id,0,'cover',cover.faces.length)}
      <div class="name">${label(g.index)}</div>
      <div class="meta">${g.size} walk${g.size>1?'s':''} · ${g.first===g.last||g.size===1?when(g.last,true):when(g.first,true)+' – '+when(g.last,true)}</div>
      ${g.cohesion!=null?`<div class="meta">faces ${(100*g.cohesion).toFixed(0)}% alike within the group</div>`:''}
      ${g.dashboard_group_id?`<div class="meta">confirmed for dashboard (${g.confirmed_walk_count} of ${g.size} walks)</div>`:''}
      ${g.confirmed_conflict?`<div class="meta warn">walks already confirmed in different groups</div>`:''}
      ${others.length?`<div class="strip">${others.map(w=>face(w.id,0,'',w.faces.length)).join('')}</div>`:''}
    </div>`;}).join('');
  $('people').querySelectorAll('.person').forEach(el=>el.onclick=()=>select(el.dataset.id));
  const nf=data.without_faces;
  $('nofaceCard').hidden=!nf.length;
  $('nofaceSum').textContent=`${nf.length} analysed walk${nf.length===1?'':'s'} with no usable face (back to the camera, too small, or face capture off)`;
  $('noface').innerHTML=nf.map(w=>`<tr><td><a href="/walks#${encodeURIComponent(w.id)}">${when(w.created_at)}</a></td>
    <td class="num">${dur(w.duration_s)}</td><td>${w.tone?`<span class="pill t-${esc(w.tone)}">${esc(w.tone)}</span> `:''}${esc(w.headline)}</td></tr>`).join('');
  renderDetail();
}

function select(id){selected=(id===selected)?null:id;history.replaceState(null,'',location.pathname+location.search+(selected?'#'+encodeURIComponent(selected):''));
  render();if(selected)$('detail').scrollIntoView({behavior:'smooth',block:'start'});}

function renderDetail(){
  const g=selected&&data.groups.map((x,i)=>({...x,index:i})).find(x=>x.id===selected);
  if(!g){$('detail').innerHTML='';return;}
  const sp=g.walks.filter(w=>w.gait_speed_mps!=null).map(w=>w.gait_speed_mps);
  const cad=g.walks.filter(w=>w.cadence_spm!=null).map(w=>w.cadence_spm);
  const avg=a=>a.reduce((x,y)=>x+y,0)/a.length;
  let h=`<div class="card"><button class="close" onclick="select(null)">close</button>
    <h2>${label(g.index)} <span class="muted" style="font-weight:400;font-size:.85rem">· ${g.size} walk${g.size>1?'s':''}
      · first ${when(g.first)} · last ${when(g.last)}</span></h2>
    <div class="faces">${g.walks.slice(0,16).map(w=>face(w.id,0,'',w.faces.length)).join('')}</div>
    <p class="note">${sp.length?`Average speed ${avg(sp).toFixed(2)} m/s over ${sp.length} walk${sp.length>1?'s':''}. `:''}${cad.length?`Average cadence ${avg(cad).toFixed(0)} steps/min. `:''}
      ${g.nearest_outside!=null&&g.nearest_outside>=data.strict-0.05?`<span class="warn">A walk outside this group is ${(100*g.nearest_outside).toFixed(0)}% alike: this person may also appear in another group.</span>`:''}</p>
    <div class="scroll"><table><thead><tr><th></th><th>Recorded</th><th class="num">Length</th><th>Result</th>
      <th class="num">Quality</th><th class="num">Strides</th><th class="num">Speed</th><th class="num">Cadence</th><th class="num">Faces</th><th></th></tr></thead><tbody>`;
  for(const w of g.walks){
    h+=`<tr class="walk" data-id="${esc(w.id)}"><td>${face(w.id,0,'f',w.faces.length)}</td><td style="white-space:nowrap">${when(w.created_at)}</td>
      <td class="num">${dur(w.duration_s)}</td>
      <td>${w.tone?`<span class="pill t-${esc(w.tone)}">${esc(w.tone)}</span> `:''}${esc(w.headline)}</td>
      <td class="num">${w.quality_score!=null?w.quality_score.toFixed(2):''}</td><td class="num">${w.strides_valid??''}</td>
      <td class="num">${w.gait_speed_mps!=null?w.gait_speed_mps.toFixed(2)+' m/s':''}</td>
      <td class="num">${w.cadence_spm!=null?w.cadence_spm.toFixed(0):''}</td><td class="num">${w.faces.length}</td>
      <td style="white-space:nowrap"><a href="/walks#${encodeURIComponent(w.id)}" onclick="event.stopPropagation()">details</a></td></tr>
      <tr class="player" data-for="${esc(w.id)}" hidden><td colspan="10"></td></tr>`;
  }
  const allConfirmed=g.dashboard_group_id&&g.confirmed_walk_count===g.size;
  h+=`</tbody></table></div><p class="note">Click a walk to play its annotated replay here; “details” opens its full result.</p>
    <div class="namefields">
      <label>Name <input id="groupName" maxlength="100" value="${esc(g.dashboard_display_name||'')}" placeholder="Resident name"></label>
      <label>Room <input id="groupRoom" maxlength="50" value="${esc(g.dashboard_room||'')}" placeholder="Room"></label>
    </div>
    <p class="note">Name this person here, while the faces above are visible. Name and room sync to the dashboard; face pictures and embeddings stay on this device.</p>
    <p><button class="confirmbtn" id="confirmGroup" ${g.confirmed_conflict?'disabled':''}>${allConfirmed?'Save name/room and resync walks':g.dashboard_group_id?'Confirm these walks for dashboard':'Confirm this group for dashboard'}</button></p>
    <p class="note">${g.confirmed_conflict?'Some walks above are already confirmed in different dashboard groups. Group correction is not in this slice, so this suggested group cannot be confirmed as shown.':'Confirmation is a human decision after checking the faces. Only a pseudonymous group id and gait measures sync; face pictures and embeddings stay on this device. New walks are not added automatically yet: confirm the updated group again when they appear.'}</p>
    <p><button class="dangerbtn" id="deleteGroup">Delete all ${g.size} walk${g.size>1?'s':''} for this person…</button></p>
    <p class="note">Deletes every walk listed above on this device and, when cloud sync is on, its cloud copy and replay video. Check the faces first: groups are suggestions and may include another person or miss walks in another group.</p></div>`;
  $('detail').innerHTML=h;
  $('detail').querySelectorAll('tr.walk').forEach(tr=>tr.onclick=()=>togglePlayer(tr.dataset.id,g));
  $('confirmGroup').onclick=()=>confirmGroup(g);
  $('deleteGroup').onclick=()=>deleteGroup(g);
}

async function confirmGroup(g){
  const ids=g.walks.map(w=>w.id);
  if(!confirm(`Confirm these ${ids.length} walk${ids.length>1?'s':''} as one person for the staff dashboard?\n\n`+
    'Check the faces above first. Only a pseudonymous group id and gait measures sync; face pictures and embeddings stay on this device.'))return;
  try{
    const display_name=$('groupName').value.trim(), room=$('groupRoom').value.trim();
    const r=await fetch('/people/confirm-group',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({ids,display_name,room})});
    const out=await r.json().catch(()=>({}));
    if(!r.ok||!out.ok)throw new Error(out.message||('confirm failed ('+r.status+')'));
    alert(out.cloud_enabled?`Confirmed. ${out.queued} already-synced walk(s) queued to sync again; the person will appear on the dashboard after sync.`:'Confirmed on this device. Turn on cloud sync to show this person on the dashboard.');
    await load();
  }catch(e){alert(e.message);}
}

async function deleteGroup(g){
  const ids=g.walks.map(w=>w.id);
  if(!confirm(`Delete all ${ids.length} walk${ids.length>1?'s':''} listed for ${label(g.index)}?\n\n`+
    'This deletes the device copies, cloud records and replay videos. It cannot be undone.\n\n'+
    'Groups are suggestions: check the faces above first. Walks of this person in another group are not deleted.'))return;
  try{
    const r=await fetch('/walks/delete-many',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({ids})});
    const out=await r.json().catch(()=>({}));
    if(!r.ok||!out.ok)throw new Error(out.message||('delete failed ('+r.status+')'));
    alert(out.message);
    selected=null;history.replaceState(null,'',location.pathname+location.search);
    await load();
  }catch(e){alert(e.message);}
}

function togglePlayer(id,g){
  const row=$('detail').querySelector(`tr.player[data-for="${CSS.escape(id)}"]`);
  if(!row)return;
  if(!row.hidden){row.hidden=true;row.firstElementChild.innerHTML='';return;}
  const w=g.walks.find(x=>x.id===id);
  row.firstElementChild.innerHTML=w&&w.has_overlay
    ?`<video controls autoplay preload="metadata" src="/walks/media/${encodeURIComponent(id)}/overlay.mp4"></video>
      <div class="faces">${w.faces.map((f,i)=>face(id,i,'',i+1,true)).join('')}</div>`
    :'<span class="muted">No annotated replay was kept for this walk.</span>';
  row.hidden=false;
}

$('strict').oninput=()=>{$('strictVal').textContent=(+$('strict').value).toFixed(2);};
$('strict').onchange=()=>{strict=+$('strict').value;
  history.replaceState(null,'','?strict='+strict.toFixed(2)+(selected?'#'+encodeURIComponent(selected):''));load();};
$('singles').onchange=render;
load();
// Refresh now and then for new walks, but never while a replay is open.
setInterval(()=>{if(!document.querySelector('tr.player:not([hidden])'))load();},60000);
</script></body></html>"""
