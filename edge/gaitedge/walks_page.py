"""The live view's **walks** page: what is stored, what is being analysed, and
what each walk measured.

It reads the on-disk queue (``spool/``) directly, so it shows the same thing
after a restart as before it. The only changes it makes are the ones a person
asks for, and like calibration they are accepted only from the device itself
(an SSH tunnel counts) unless ``preview.allow_remote_changes`` is set:
deleting one walk, clearing all walks, and pausing or resuming recording.
With cloud sync on, a deletion also removes the cloud copy.

* ``/walks``                    the page
* ``/walks/list``               queue summary and every stored walk (JSON)
* ``/walks/job/<id>``           one walk: its history, result and analysis log
* ``/walks/media/<id>/overlay.mp4``  the annotated replay (device only)
* ``POST /walks/delete``  ``{"id": ...}``        delete one walk
* ``POST /walks/delete-many`` ``{"ids": [...]}`` delete a named set of walks
* ``POST /walks/delete-failed`` ``{"confirm": "delete-failed"}`` delete failed walks
* ``POST /walks/clear``   ``{"confirm": "clear"}``  delete every stored walk
* ``POST /walks/recording``  ``{"paused": true|false}``  pause or resume

The replay shows a person, so like calibration changes it is served only to
the device itself (an SSH or VS Code tunnel counts) unless
``preview.allow_remote_changes`` is set.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from statistics import median
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from .spool import STATES, UNDELIVERED, Job

if TYPE_CHECKING:  # pragma: no cover
    from .agent import Agent
    from .preview import Request

_JOB_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,200}$")
#: Files a job folder may hold that the page offers.
_MEDIA = {"overlay.mp4": "video/mp4"}
#: How many of the result's gait events the detail view returns.
_MAX_EVENTS = 400


def routes(agent: "Agent") -> tuple[dict, dict]:
    page = _WalksPage(agent)
    get = {"/walks": page.html, "/walks/": page.html, "/walks/list": page.listing}
    prefix = {"/walks/job/": page.job, "/walks/media/": page.media}
    return get, prefix


def post_routes(agent: "Agent") -> dict:
    """The page's changes: delete, clear, pause. Loopback-only (see preview)."""

    def delete(body: dict):
        job_id = str(body.get("id") or "")
        if not _JOB_ID.match(job_id):
            return _json(400, {"ok": False, "message": "not a walk id"})
        try:
            return _json(200, {"ok": True, "message": agent.delete_walk(job_id)})
        except LookupError as exc:
            return _json(404, {"ok": False, "message": str(exc)})
        except (RuntimeError, ValueError) as exc:
            return _json(409, {"ok": False, "message": str(exc)})

    def delete_many(body: dict):
        ids = body.get("ids")
        if not isinstance(ids, list) or not ids or len(ids) > 500 \
                or any(not isinstance(i, str) or not _JOB_ID.match(i) for i in ids):
            return _json(400, {"ok": False, "message": "send {\"ids\": [walk id, ...]}"})
        try:
            return _json(200, {"ok": True, "message": agent.delete_walks(ids)})
        except LookupError as exc:
            return _json(404, {"ok": False, "message": str(exc)})
        except (RuntimeError, ValueError) as exc:
            return _json(409, {"ok": False, "message": str(exc)})

    def delete_failed(body: dict):
        if body.get("confirm") != "delete-failed":
            return _json(400, {"ok": False,
                               "message": 'send {"confirm": "delete-failed"}'})
        try:
            return _json(200, {"ok": True,
                               "message": agent.delete_failed_walks()})
        except RuntimeError as exc:
            return _json(409, {"ok": False, "message": str(exc)})

    def clear(body: dict):
        if body.get("confirm") != "clear":
            return _json(400, {"ok": False, "message": 'send {"confirm": "clear"}'})
        try:
            return _json(200, {"ok": True, "message": agent.clear_walks()})
        except RuntimeError as exc:
            return _json(409, {"ok": False, "message": str(exc)})

    def recording(body: dict):
        paused = body.get("paused")
        if not isinstance(paused, bool):
            return _json(400, {"ok": False, "message": 'send {"paused": true} or false'})
        agent.set_recording_paused(paused, by="walks page")
        return _json(200, {"ok": True, "message": "recording paused" if paused
                           else "recording resumed"})

    return {"/walks/delete": delete, "/walks/delete-many": delete_many,
            "/walks/delete-failed": delete_failed,
            "/walks/clear": clear, "/walks/recording": recording}


def _json(status: int, payload) -> tuple:
    return status, "application/json", json.dumps(payload, default=str).encode()


class _WalksPage:
    def __init__(self, agent: "Agent"):
        self.agent = agent
        self.settings = agent.settings
        self.spool = agent.spool
        # result.json is ~25 kB; the listing needs a few numbers from each.
        self._compact_cache: dict[Path, tuple[float, dict]] = {}

    # -- pages -----------------------------------------------------------------
    def html(self):
        return 200, "text/html; charset=utf-8", PAGE.encode()

    def listing(self):
        jobs: list[dict] = []
        sizes: dict[str, float] = {}
        for state in STATES:
            total = 0
            for job in self.spool.jobs(state):
                row, size = self._row(job)
                total += size
                jobs.append(row)
            sizes[state] = round(total / 1e6, 1)
        jobs.sort(key=lambda r: r.get("created_at") or r["id"], reverse=True)

        model = self._analysis_model(jobs)
        ratio = model[1] if model else None
        pending_estimates = [self._estimate(model, r.get("duration_s"))
                             for r in jobs if r["state"] == "pending"]
        backlog_s = (sum(pending_estimates)
                     if model and all(v is not None for v in pending_estimates)
                     else None)
        current = next((r for r in jobs if r["state"] == "processing"), None)
        if current is not None and model:
            expected = self._estimate(model, current.get("duration_s"))
            if expected is not None:
                current["expected_s"] = round(expected)
                elapsed = current.get("elapsed_s") or 0
                # The estimate is a typical total, not a deadline. Once a
                # walk passes it, the remaining time is unknown; keep a
                # small allowance in the backlog instead of pretending the
                # current walk is already finished.
                remaining = (max(0.0, expected - elapsed) if elapsed <= expected
                             else max(5.0, expected * 0.25))
                if backlog_s is not None:
                    backlog_s += remaining
        mode = None
        try:
            mode = self.agent.processing_mode()
        except Exception:  # noqa: BLE001
            pass
        root = self.settings.root
        return _json(200, {
            "device": self.settings.device_id,
            "site": self.settings["device.site"],
            "now": time.time(),
            "state": self.agent._status.get("state"),
            "recording": getattr(self.agent, "_clip_started", None) is not None,
            "processing_mode": mode,
            "server": bool(self.agent.uploader.configured),
            "cloud": getattr(self.agent, "cloud", None) is not None,
            "changes_allowed": bool(self.settings["preview.allow_remote_changes"]),
            "counts": {s: sum(1 for r in jobs if r["state"] == s) for s in STATES},
            "sizes_mb": sizes,
            "disk": {
                "used_gb": round(sum(sizes.values()) / 1e3, 2),
                "undelivered_gb": round(sum(sizes[s] for s in UNDELIVERED) / 1e3, 2),
                "allowance_gb": float(self.settings["storage.max_disk_gb"]),
                "free_gb": round(shutil.disk_usage(root).free / 1e9, 1),
                "keep_days": float(self.settings["storage.keep_days"]),
            },
            "cpu_temp_c": _cpu_temp(),
            "analysis_ratio": round(ratio, 2) if ratio else None,
            "backlog_s": round(backlog_s) if backlog_s is not None else None,
            "discarded": list(getattr(self.agent, "discarded", [])),
            "recording_status": (self.agent.recording_status()
                                 if hasattr(self.agent, "recording_status") else None),
            "jobs": jobs,
        })

    def job(self, request: "Request"):
        job = self._find(request.rest.strip("/"))
        if job is None:
            return _json(404, {"error": "no such walk"})
        data = dict(job.data)
        data["state"] = job.state
        result = _read_json(job.dir / "result.json")
        if result is not None:
            result = _trim_result(result)
        log_tail = None
        log = job.dir / "analysis.log"
        if log.exists():
            log_tail = _tail(log, 6000)
        files = sorted(({"name": p.name, "mb": round(p.stat().st_size / 1e6, 2)}
                        for p in job.dir.iterdir() if p.is_file()),
                       key=lambda f: f["name"])
        overlay = (job.dir / "overlay.mp4").exists()
        return _json(200, {
            "job": data, "result": result, "log_tail": log_tail, "files": files,
            "overlay_url": f"/walks/media/{job.id}/overlay.mp4" if overlay else None,
            "media_allowed": self._media_allowed(request),
        })

    def media(self, request: "Request"):
        parts = request.rest.strip("/").split("/")
        if len(parts) != 2 or parts[1] not in _MEDIA:
            return 404, "text/plain", b"not found"
        if not self._media_allowed(request):
            return 403, "text/plain", (b"recordings of people are only shown on the device "
                                       b"itself (or set preview.allow_remote_changes)")
        job = self._find(parts[0])
        path = job.dir / parts[1] if job else None
        if path is None or not path.is_file():
            return 404, "text/plain", b"not found"
        return _file_range(path, _MEDIA[parts[1]], request.headers.get("Range"))

    # -- helpers ---------------------------------------------------------------
    def _media_allowed(self, request: "Request") -> bool:
        return request.local or bool(self.settings["preview.allow_remote_changes"])

    def _find(self, job_id: str) -> Optional[Job]:
        if not _JOB_ID.match(job_id or ""):
            return None
        for state in STATES:
            folder = self.spool.root / state / job_id
            if (folder / "job.json").is_file() or folder.is_dir():
                data = _read_json(folder / "job.json") or {"id": job_id,
                                                           "unreadable_manifest": True}
                return Job(folder, data)
        return None

    def _row(self, job: Job) -> tuple[dict, int]:
        d = job.data
        size = 0
        names = set()
        try:
            for p in job.dir.iterdir():
                if p.is_file():
                    size += p.stat().st_size
                    names.add(p.name)
        except OSError:
            pass
        history = d.get("history") or []
        row = {
            "id": d.get("id", job.dir.name), "state": job.state,
            "created_at": d.get("created_at") or _created_from_id(job.dir.name),
            "trigger": d.get("trigger"),
            "duration_s": d.get("duration_s"), "frames": d.get("frames"),
            "dropped_frames": d.get("dropped_frames"),
            "camera": d.get("camera"), "summary": d.get("summary"),
            "analysis_s": d.get("analysis_s"), "processed_on": d.get("processed_on"),
            "attempts": d.get("attempts"), "next_attempt_at": d.get("next_attempt_at"),
            "error": d.get("error"), "recovered": d.get("recovered"),
            "unreadable": bool(d.get("unreadable_manifest")),
            "last_event": history[-1] if history else None,
            "size_mb": round(size / 1e6, 1),
            "has_overlay": "overlay.mp4" in names, "has_clip": d.get("clip", "clip.mkv") in names,
            "walk_id": (d.get("server") or {}).get("walk_id"),
            "in_cloud": bool((d.get("cloud") or {}).get("synced_at")),
        }
        if job.state == "processing":
            started = _event_time(history, "analysis started")
            if started is not None:
                row["elapsed_s"] = round(time.time() - started)
        if "result.json" in names:
            row.update(self._compact(job.dir / "result.json"))
        return row, size

    def _compact(self, path: Path) -> dict:
        """The few result numbers the table shows, cached by file time."""
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return {}
        hit = self._compact_cache.get(path)
        if hit and hit[0] == mtime:
            return hit[1]
        r = _read_json(path) or {}
        m = r.get("metrics") or {}
        compact = {
            "metrics": {k: m.get(k) for k in ("gait_speed_mps", "cadence_spm",
                                               "stride_time_cv_pct", "double_support_pct",
                                               "step_length_asymmetry_pct", "n_passes")},
            "cards": [{"name": c.get("name"), "status": c.get("status"),
                       "value": c.get("value")} for c in r.get("cards") or []],
            "n_flags": len(r.get("flags") or []),
            "n_blockers": sum(1 for f in r.get("recording_feedback") or []
                              if f.get("severity") == "blocker"),
            "faces": len((r.get("identity") or {}).get("faces") or []),
            "speed_from": ((r.get("processing") or {}).get("geometry") or {}).get("speed_from"),
        }
        if len(self._compact_cache) > 500:
            self._compact_cache.clear()
        self._compact_cache[path] = (mtime, compact)
        return compact

    @staticmethod
    def _analysis_model(rows: list[dict]) -> Optional[tuple[float, float]]:
        """Typical analysis time as ``intercept + slope * clip seconds``.

        Rows arrive newest first. Only the latest 20 finished analyses are
        used, so old hardware, settings, or a long-ago slow walk do not keep
        distorting the estimate. With enough spread in clip lengths, a line
        captures the fixed startup cost (model loading, overlay rendering)
        that a single seconds-per-second ratio misses. Otherwise the median
        ratio is the safer summary.
        """
        pairs = []
        for r in rows:
            if r.get("state") not in ("done", "failed", "upload"):
                continue
            try:
                analysis_s = float(r.get("analysis_s") or 0)
                duration_s = float(r.get("duration_s") or 0)
            except (TypeError, ValueError):
                continue
            if analysis_s > 0 and duration_s > 0:
                pairs.append((duration_s, analysis_s))
            if len(pairs) >= 20:
                break
        if not pairs:
            return None
        durations = [d for d, _ in pairs]
        if len(pairs) >= 3 and max(durations) - min(durations) >= 5:
            mean_d = sum(durations) / len(durations)
            mean_a = sum(a for _, a in pairs) / len(pairs)
            denom = sum((d - mean_d) ** 2 for d in durations)
            if denom > 0:
                slope = sum((d - mean_d) * (a - mean_a)
                            for d, a in pairs) / denom
                if slope > 0:
                    intercept = mean_a - slope * mean_d
                    return (max(0.0, min(intercept, 120.0)),
                            min(slope, 20.0))
        return 0.0, median(a / d for d, a in pairs)

    @staticmethod
    def _estimate(model: Optional[tuple[float, float]],
                  duration_s) -> Optional[float]:
        if model is None:
            return None
        try:
            duration = float(duration_s or 0)
        except (TypeError, ValueError):
            return None
        if duration <= 0:
            return None
        intercept, slope = model
        return max(1.0, intercept + slope * duration)

    @classmethod
    def _analysis_estimate(cls, rows: list[dict], duration_s) -> Optional[float]:
        return cls._estimate(cls._analysis_model(rows), duration_s)

    @classmethod
    def _analysis_ratio(cls, rows: list[dict]) -> Optional[float]:
        model = cls._analysis_model(rows)
        return model[1] if model else None


# --------------------------------------------------------------------------
def _trim_result(result: dict) -> dict:
    """The result without what a person cannot read: face embeddings (128
    numbers each) are replaced by their score, size and time."""
    out = dict(result)
    identity = dict(out.get("identity") or {})
    if identity.get("faces"):
        identity["faces"] = [{k: f.get(k) for k in ("score", "size_px", "t")}
                             for f in identity["faces"]]
    out["identity"] = identity
    events = out.get("events") or []
    out["n_events"] = len(events)
    out["events"] = events[:_MAX_EVENTS]
    return out


def _file_range(path: Path, ctype: str, range_header: Optional[str]) -> tuple:
    size = path.stat().st_size
    headers = {"Accept-Ranges": "bytes"}
    match = re.match(r"bytes=(\d*)-(\d*)$", (range_header or "").strip())
    if not match or (not match.group(1) and not match.group(2)):
        return 200, ctype, path.read_bytes(), headers
    if match.group(1):
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else size - 1
    else:  # suffix range: the last N bytes
        start = max(0, size - int(match.group(2)))
        end = size - 1
    end = min(end, size - 1)
    if start > end or start >= size:
        return 416, "text/plain", b"", {**headers, "Content-Range": f"bytes */{size}"}
    with open(path, "rb") as f:
        f.seek(start)
        body = f.read(end - start + 1)
    return 206, ctype, body, {**headers, "Content-Range": f"bytes {start}-{end}/{size}"}


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _tail(path: Path, max_bytes: int) -> str:
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        text = f.read().decode("utf-8", "replace").replace("\r", "\n")
    lines = text.splitlines()
    if size > max_bytes and lines:
        lines = lines[1:]  # the first line is probably cut
    return "\n".join(lines)


def _event_time(history: list, event: str) -> Optional[float]:
    for item in reversed(history):
        if item.get("event") == event:
            try:
                return time.mktime(time.strptime(item["at"], "%Y-%m-%dT%H:%M:%S%z"))
            except (KeyError, ValueError):
                return None
    return None


def _created_from_id(job_id: str) -> Optional[str]:
    """Job ids start with their local start time (``20261126T175511-...``)."""
    try:
        t = time.strptime(job_id[:15], "%Y%m%dT%H%M%S")
    except ValueError:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%S", t) + time.strftime("%z")


def _cpu_temp() -> Optional[float]:
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
    except (OSError, ValueError):
        return None


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>gaitedge walks</title>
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
  h2{font-size:1.05rem;margin:0 0 .6rem} h3{font-size:.95rem;margin:1rem 0 .4rem;color:var(--muted)}
  .card{background:var(--card);border-radius:12px;padding:1rem 1.2rem;margin-bottom:1rem}
  .muted{color:var(--muted)} .ok{color:var(--accent)} .bad{color:var(--bad)} .warn{color:var(--warn)}
  .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.7rem;margin-bottom:1rem}
  .tile{background:var(--card);border-radius:12px;padding:.8rem 1rem}
  .tile .k{color:var(--muted);font-size:.8rem;text-transform:uppercase;letter-spacing:.04em}
  .tile .v{font-size:1.5rem;font-weight:800;margin-top:.15rem;font-variant-numeric:tabular-nums}
  .tile .s{color:var(--muted);font-size:.82rem}
  .bar{height:6px;background:var(--card2);border-radius:3px;overflow:hidden;margin-top:.45rem}
  .bar>i{display:block;height:100%;background:var(--accent)}
  .pill{display:inline-block;padding:.08rem .55rem;border-radius:999px;font-size:.78rem;font-weight:700;
    background:var(--line);color:var(--ink);white-space:nowrap}
  .st-recording{background:#b42318;color:#fff} .st-pending{background:#4a3d1c;color:#f3d38d}
  .st-processing{background:#1d3f63;color:#b8d8ff} .st-upload{background:#3a2f55;color:#d6c8ff}
  .st-done{background:#16443d;color:#9fe3d5} .st-failed{background:#5a2620;color:#ffc2b8}
  .t-good{background:#16443d;color:#9fe3d5} .t-watch{background:#4a3d1c;color:#f3d38d}
  .t-attention{background:#5a2620;color:#ffc2b8} .t-insufficient{background:var(--line);color:var(--muted)}
  .filters{display:flex;gap:.4rem;flex-wrap:wrap;margin-bottom:.7rem}
  .filters button{background:var(--card2);color:var(--muted);border:1px solid var(--line);border-radius:999px;
    padding:.25rem .75rem;cursor:pointer;font:inherit}
  .filters button.on{background:var(--accent);color:#04201c;border-color:var(--accent);font-weight:700}
  .scroll{overflow-x:auto}
  table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
  th{text-align:left;color:var(--muted);font-weight:600;font-size:.8rem;padding:.4rem .5rem;border-bottom:1px solid var(--line);white-space:nowrap}
  td{padding:.45rem .5rem;border-bottom:1px solid #1a3038;vertical-align:top}
  tbody tr{cursor:pointer} tbody tr:hover{background:#18303a} tbody tr.sel{background:#1d3a45}
  td.num{text-align:right;white-space:nowrap}
  .headline{max-width:28rem}
  .prog{height:4px;background:var(--card2);border-radius:2px;margin-top:.3rem;overflow:hidden;width:9rem}
  .prog>i{display:block;height:100%;background:var(--info)}
  .bar>i.overdue,.prog>i.overdue{background:repeating-linear-gradient(45deg,var(--warn) 0 6px,#b97a24 6px 12px)}
  .metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:.6rem}
  .metric{background:var(--card2);border-radius:10px;padding:.65rem .8rem;border-left:4px solid var(--line)}
  .metric.good{border-color:var(--accent)} .metric.attention{border-color:var(--bad)}
  .metric.neutral{border-color:var(--info)} .metric.unmeasured{opacity:.65}
  .metric .n{color:var(--muted);font-size:.8rem} .metric .val{font-size:1.15rem;font-weight:700;margin:.1rem 0}
  .metric .note{color:var(--muted);font-size:.8rem}
  .fb{border-left:4px solid var(--line);padding:.4rem .7rem;margin:.4rem 0;background:var(--card2);border-radius:0 8px 8px 0}
  .fb.blocker{border-color:var(--bad)} .fb.major{border-color:var(--warn)} .fb.minor{border-color:var(--info)}
  .fb .t{font-weight:700} .fb .d,.fb .f{color:var(--muted);font-size:.86rem}
  .grid2{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:1rem}
  @media (max-width:900px){.grid2{grid-template-columns:1fr}}
  video{width:100%;border-radius:8px;background:#000}
  dl{display:grid;grid-template-columns:max-content 1fr;gap:.25rem .9rem;margin:0}
  dt{color:var(--muted)} dd{margin:0;word-break:break-word}
  pre{background:var(--card2);border-radius:8px;padding:.7rem;max-height:22rem;overflow:auto;font-size:.75rem;color:#b9cbd0;white-space:pre-wrap;word-break:break-all}
  ol.hist{margin:0;padding-left:1.2rem} ol.hist li{color:var(--muted);margin:.15rem 0} ol.hist b{color:var(--ink);font-weight:600}
  .close{float:right;background:var(--line);color:var(--ink);border:0;border-radius:8px;padding:.3rem .7rem;cursor:pointer}
  .empty{color:var(--muted);padding:1rem 0}
  details summary{cursor:pointer;color:var(--muted)}
  .rechead{display:flex;align-items:center;gap:.8rem;flex-wrap:wrap}
  .big{font-size:1.25rem;font-weight:800}
  .dot{width:.8rem;height:.8rem;border-radius:50%;display:inline-block;background:var(--muted)}
  .dot.recording{background:#e5484d;animation:blink 1s steps(2,start) infinite}
  .dot.watching{background:var(--accent)} .dot.off{background:var(--warn)}
  .dot.paused,.dot.camera-off{background:var(--bad)}
  @keyframes blink{to{opacity:.35}}
  .recfacts{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:.4rem 1.2rem;margin-top:.7rem}
  .recfacts div{color:var(--muted);font-size:.86rem} .recfacts b{color:var(--ink);font-weight:600}
  code{background:var(--card2);padding:.1rem .35rem;border-radius:4px;font-size:.82rem}
  .btn{background:var(--line);color:var(--ink);border:0;border-radius:8px;padding:.35rem .8rem;cursor:pointer;font:inherit}
  .btn.danger{background:#5a2620;color:#ffc2b8} .btn.danger:hover{background:#7a2e25}
  .btn:disabled{opacity:.5;cursor:default}
  .actions{display:flex;gap:.5rem;flex-wrap:wrap;align-items:center;margin-top:.7rem}
  #toast{position:fixed;bottom:1rem;left:50%;transform:translateX(-50%);background:var(--card);border:1px solid var(--line);
    border-radius:10px;padding:.6rem 1rem;max-width:90vw;box-shadow:0 6px 24px #0008} #toast.bad{border-color:var(--bad)}
</style></head><body><main>
<h1><span>Walks <span id="dev" class="muted" style="font-size:.9rem;font-weight:400"></span></span>
  <a href="/">live view</a><a href="/people">people</a><a href="/calibrate">calibrate</a>
  <span id="updated" class="muted" style="margin-left:auto;font-size:.8rem;font-weight:400"></span></h1>

<div class="card" id="recCard" hidden></div>
<div class="tiles" id="tiles"></div>
<div id="detail"></div>

<div class="card">
  <div style="display:flex;gap:.6rem;align-items:flex-start;flex-wrap:wrap">
    <div class="filters" id="filters" style="flex:1"></div>
    <button class="btn danger" id="deleteFailed" title="delete failed walks only" hidden></button>
    <button class="btn danger" id="clearAll" title="delete every stored walk">Clear all walks…</button></div>
  <div class="scroll"><table>
    <thead><tr><th>Recorded</th><th>State</th><th class="num">Length</th><th>Result</th>
      <th class="num">Quality</th><th class="num">Strides</th><th class="num">Speed</th><th class="num">Cadence</th>
      <th class="num">Analysis</th><th class="num">Size</th></tr></thead>
    <tbody id="rows"></tbody></table></div>
  <div id="empty" class="empty" hidden>No walks stored.</div>
</div>

<div class="card" id="discardedCard" hidden><h2>Recently discarded <span class="muted" style="font-weight:400;font-size:.85rem">
  — no gait could be measured, so the clip was deleted on the device (since the service started)</span></h2>
  <div class="scroll"><table><thead><tr><th>Recorded</th><th class="num">Length</th><th>Reason</th><th>When</th></tr></thead>
  <tbody id="discarded"></tbody></table></div></div>
</main>
<div id="toast" hidden></div>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const STATE_LABEL={recording:'recording',pending:'waiting',processing:'analysing',upload:'to upload',done:'done',failed:'failed'};
let filter='all', selected=decodeURIComponent(location.hash.slice(1))||null, last=null, detailFor=null;

function dur(s){if(s==null)return'';s=Math.round(s);if(s<60)return s+' s';const m=Math.floor(s/60);
  if(m<60)return m+' min '+String(s%60).padStart(2,'0')+' s';return Math.floor(m/60)+' h '+String(m%60).padStart(2,'0')+' min';}
function when(iso){if(!iso)return'';const d=new Date(iso.replace(/([+-]\d\d)(\d\d)$/,'$1:$2'));
  if(isNaN(d))return iso;const today=new Date().toDateString()===d.toDateString();
  return (today?'':d.toLocaleDateString([], {day:'numeric',month:'short'})+' ')+d.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'});}
function num(v,d=1,unit=''){return v==null?'<span class="muted">–</span>':(+v).toFixed(d)+unit;}
function pill(cls,text){return `<span class="pill ${cls}">${esc(text)}</span>`;}

function tile(k,v,s,frac){return `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div>`+
  (s?`<div class="s">${s}</div>`:'')+(frac!=null?`<div class="bar"><i class="${frac>1?'overdue':''}" style="width:${Math.min(100,100*frac).toFixed(1)}%"></i></div>`:'')+`</div>`;}

function renderTiles(d){
  const c=d.counts, waiting=c.pending+c.processing;
  const cur=d.jobs.find(j=>j.state==='processing');
  let analysing='idle', sub='';
  if(cur){analysing=dur(cur.elapsed_s);sub=!cur.expected_s?'running':cur.elapsed_s>cur.expected_s?`longer than usual (~${dur(cur.expected_s)})`:`usually about ~${dur(cur.expected_s)}`;}
  const tiles=[
    tile('Analysis', esc(d.processing_mode||'–'), [d.server&&'sent to the server',d.cloud&&'synced to the cloud dashboard'].filter(Boolean).join(' · ')||'results kept on device'),
    tile('Waiting', waiting, d.backlog_s!=null&&waiting?`about ${dur(d.backlog_s)} of analysis left`:(waiting?'no timing yet':'queue empty')),
    tile('Analysing', analysing, sub, cur&&cur.expected_s?cur.elapsed_s/cur.expected_s:null),
    tile('Done', c.done, `${c.upload} to upload · ${c.failed} failed`),
    tile('Analysis speed', d.analysis_ratio?d.analysis_ratio.toFixed(1)+'×':'–', 'seconds of work per second of video'),
    tile('Storage', d.disk.used_gb.toFixed(1)+' GB', `of ${d.disk.allowance_gb} GB allowed · ${d.disk.free_gb} GB free on disk`,
      d.disk.used_gb/d.disk.allowance_gb),
    tile('CPU', d.cpu_temp_c!=null?d.cpu_temp_c.toFixed(0)+' °C':'–', d.cpu_temp_c>80?'<span class="bad">throttling likely</span>':'temperature'),
  ];
  $('tiles').innerHTML=tiles.join('');
}

function renderFilters(d){
  const c=d.counts, total=d.jobs.length;
  const opts=[['all','all',total],['waiting','waiting',c.pending+c.processing+c.recording],['done','done',c.done+c.upload],['failed','failed',c.failed]];
  $('filters').innerHTML=opts.map(([k,l,n])=>`<button data-f="${k}" class="${filter===k?'on':''}">${l} (${n})</button>`).join('');
  $('filters').querySelectorAll('button').forEach(b=>b.onclick=()=>{filter=b.dataset.f;render();});
  const del=$('deleteFailed'); del.hidden=!c.failed;
  del.textContent=`Delete ${c.failed} failed…`;
}

function match(j){if(filter==='all')return true;if(filter==='waiting')return['pending','processing','recording'].includes(j.state);
  if(filter==='done')return['done','upload'].includes(j.state);return j.state===filter;}

function resultCell(j){
  if(j.summary){const s=j.summary;
    return `${pill('t-'+(s.tone||'insufficient'),s.tone||'?')} <span class="headline">${esc(s.headline)}</span>`+
      (j.n_blockers?` <span class="bad" title="recording problems that block a reliable read">· ${j.n_blockers} blocking</span>`:'');}
  if(j.state==='processing'){const p=j.expected_s?Math.min(1,j.elapsed_s/j.expected_s):null;
    const text=!j.expected_s?`analysing for ${dur(j.elapsed_s)}`:j.elapsed_s>j.expected_s?`analysing for ${dur(j.elapsed_s)}, longer than usual (~${dur(j.expected_s)})`:`analysing for ${dur(j.elapsed_s)}, usually about ~${dur(j.expected_s)}`;
    return `<span class="muted">${text}</span>`+
      (p!=null?`<div class="prog"><i class="${j.elapsed_s>j.expected_s?'overdue':''}" style="width:${(100*p).toFixed(0)}%"></i></div>`:'');}
  if(j.state==='failed')return `<span class="bad">${esc(j.error||(j.last_event&&j.last_event.event)||'failed')}</span>`;
  if(j.state==='upload'&&j.attempts)return `<span class="warn">upload retry ${j.attempts}</span>`;
  if(j.state==='pending')return `<span class="muted">waiting for analysis${j.recovered?' (recovered after restart)':''}</span>`;
  if(j.state==='recording')return '<span class="bad">recording now</span>';
  return '';
}

function renderRows(d){
  const rows=d.jobs.filter(match);
  $('empty').hidden=rows.length>0;
  $('rows').innerHTML=rows.map(j=>{const m=j.metrics||{}, s=j.summary||{};
    return `<tr data-id="${esc(j.id)}" class="${j.id===selected?'sel':''}">
      <td style="white-space:nowrap">${when(j.created_at)}</td>
      <td>${pill('st-'+j.state,STATE_LABEL[j.state]||j.state)}</td>
      <td class="num">${dur(j.duration_s)}${j.dropped_frames?`<div class="warn" style="font-size:.75rem">${j.dropped_frames} dropped</div>`:''}</td>
      <td>${resultCell(j)}</td>
      <td class="num">${s.quality_score!=null?`<span class="${s.quality_score<0.6?'warn':''}">${s.quality_score.toFixed(2)}</span>`:''}</td>
      <td class="num">${s.strides_valid??''}</td>
      <td class="num">${m.gait_speed_mps!=null?m.gait_speed_mps.toFixed(2)+' m/s':''}</td>
      <td class="num">${m.cadence_spm!=null?m.cadence_spm.toFixed(0):''}</td>
      <td class="num">${j.analysis_s!=null?dur(j.analysis_s):''}</td>
      <td class="num">${j.size_mb} MB</td></tr>`;}).join('');
  $('rows').querySelectorAll('tr').forEach(tr=>tr.onclick=()=>select(tr.dataset.id));
}

function renderDiscarded(d){
  $('discardedCard').hidden=!d.discarded.length;
  $('discarded').innerHTML=d.discarded.slice().reverse().map(x=>`<tr><td>${when(x.created_at)}</td>
    <td class="num">${dur(x.duration_s)}</td><td>${esc(x.headline)}</td><td class="muted">${when(x.at)}</td></tr>`).join('');
}

function renderRecording(d){
  const r=d.recording_status, el=$('recCard');
  if(!r){el.hidden=true;return;}
  el.hidden=false;
  const now=r.now==='recording'?`Recording now · ${dur(r.recording_s)}`:
    r.now==='watching'?'Recording on — watching':r.now==='off'?'Recording off':
    r.now==='paused'?'Recording paused':'Camera not running';
  const modeText={motion:'motion — records when someone walks through',manual:'manual — records only when asked',
    continuous:'continuous — fixed-length clips back to back'}[r.mode]||r.mode;
  const l=r.last, kept=Math.max(0,(r.clips_since_start||0)-(r.too_short_since_start||0));
  const st=r.settings||{}, cam=r.camera||{};
  const facts=[
    `Mode <b>${esc(modeText)}</b>`,
    r.motion!=null&&r.enabled?`Motion now <b>${(100*r.motion).toFixed(1)}%</b>`:'',
    `Last recording <b>${l?`${when(l.at)} · ${dur(l.duration_s)}${l.kept?'':' (too short, dropped)'}`:'none since start'}</b>`,
    `Since service start <b>${kept} kept · ${r.too_short_since_start||0} too short</b>`,
    r.enabled?`Clip rules <b>stop after ${st.stop_after_s}s still · keep ≥ ${st.min_clip_s}s · max ${st.max_clip_s}s</b>`:'',
    `Camera <b>${cam.width}×${cam.height} @ ${cam.fps} fps · ${esc(cam.sensor_mode)} view</b>`,
  ].filter(Boolean);
  const how=!r.enabled
    ?`Manual mode: to record automatically, set <code>trigger.mode: motion</code> in <code>/etc/gaitedge/edge.yaml</code> and restart the service.`
    :r.paused?`<button class="btn" onclick="setPaused(false)">Resume recording</button>`
    :`<button class="btn" onclick="setPaused(true)">Pause recording</button> <span>queued walks are still analysed; the pause survives a restart</span>`;
  el.innerHTML=`<div class="rechead"><span class="dot ${esc(r.now.replace(' ','-'))}"></span>
      <span class="big">${now}</span><span class="muted">${esc(r.detail)}</span></div>
    <div class="recfacts">${facts.map(f=>`<div>${f}</div>`).join('')}</div>
    <div class="actions muted" style="font-size:.82rem">${how}</div>`;
}

function toast(msg,bad){const t=$('toast');t.textContent=msg;t.className=bad?'bad':'';t.hidden=false;
  clearTimeout(toast.t);toast.t=setTimeout(()=>t.hidden=true,6000);}
async function act(path,body){
  try{const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const d=await r.json().catch(()=>({message:'HTTP '+r.status}));toast(d.message||('HTTP '+r.status),!r.ok);return r.ok;}
  catch(e){toast('service not reachable',true);return false;}}
async function deleteWalk(id){
  const cloud=last&&last.cloud?' It is also deleted from the cloud dashboard and video storage.':'';
  if(!confirm('Delete this walk, its video and its results from the device?'+cloud+'\n\nThis cannot be undone.'))return;
  if(await act('/walks/delete',{id})){select(null);poll(true);}}
$('deleteFailed').onclick=async()=>{
  const n=last?last.counts.failed:0, done=last?last.counts.done+last.counts.upload:0;
  const typed=prompt(`Delete ${n} failed walks on this device? ${done} done/to-upload walks will be kept. Any cloud copies of failed walks will also be deleted.\n\nThis cannot be undone. Type DELETE to confirm.`);
  if(typed===null)return; if(typed.trim().toUpperCase()!=='DELETE'){toast('not deleted: type DELETE to confirm',true);return;}
  if(await act('/walks/delete-failed',{confirm:'delete-failed'})){select(null);poll(true);}};
$('clearAll').onclick=async()=>{
  const n=last?last.jobs.length:0, cloud=last&&last.cloud?' and every walk of this device in the cloud':'';
  const typed=prompt(`Delete all ${n} stored walks on this device${cloud}? Walks being recorded or analysed right now are kept. Calibration and settings are kept.\n\nThis cannot be undone. Type CLEAR to confirm.`);
  if(typed===null)return; if(typed.trim().toUpperCase()!=='CLEAR'){toast('not cleared: type CLEAR to confirm',true);return;}
  if(await act('/walks/clear',{confirm:'clear'})){select(null);poll(true);}};
async function setPaused(p){if(await act('/walks/recording',{paused:p}))poll(true);}

function render(){if(!last)return;renderRecording(last);renderTiles(last);renderFilters(last);renderRows(last);renderDiscarded(last);}

async function poll(once){
  try{const r=await fetch('/walks/list',{cache:'no-store'});last=await r.json();
    $('dev').textContent=[last.device,last.site].filter(Boolean).join(' · ');
    $('updated').textContent='updated '+new Date().toLocaleTimeString();render();
    // keep an open walk current while it moves through the queue
    if(selected){const j=last.jobs.find(x=>x.id===selected);
      if(j&&detailFor&&detailFor.state!==j.state)loadDetail(selected);}
  }catch(e){$('updated').innerHTML='<span class="bad">service not reachable</span>';}
  if(!once)setTimeout(poll,3000);
}

function select(id){selected=id;history.replaceState(null,'',id?'#'+encodeURIComponent(id):location.pathname);
  render();if(id)loadDetail(id);else{$('detail').innerHTML='';detailFor=null;}}

async function loadDetail(id){
  const r=await fetch('/walks/job/'+encodeURIComponent(id),{cache:'no-store'});
  if(!r.ok){$('detail').innerHTML=`<div class="card">This walk is no longer stored. <button class="close" onclick="select(null)">close</button></div>`;detailFor=null;return;}
  const d=await r.json();detailFor={id,state:d.job.state};
  $('detail').innerHTML=detailHtml(d);
  $('detail').scrollIntoView({behavior:'smooth',block:'start'});
}

function detailHtml(d){
  const j=d.job, r=d.result, s=(r&&r.summary)||j.summary;
  let h=`<div class="card"><button class="close" onclick="select(null)">close</button>
    <h2>${when(j.created_at)} ${pill('st-'+j.state,STATE_LABEL[j.state]||j.state)}
      <span class="muted" style="font-weight:400;font-size:.8rem;margin-left:.4rem">${esc(j.id)}</span></h2>`;
  if(s){h+=`<p>${pill('t-'+(s.tone||'insufficient'),s.tone||'?')} <b>${esc(s.headline)}</b></p>
    <p class="muted">${esc(s.detail||'')}</p>`;}
  else if(j.state==='pending'||j.state==='processing'){h+=`<p class="muted">Not analysed yet.</p>`;}
  if(j.error)h+=`<p class="bad">${esc(j.error)}</p>`;

  if(r&&r.cards){h+=`<h3>Measures</h3><div class="metrics">`+r.cards.map(c=>`<div class="metric ${esc(c.status)}">
      <div class="n">${esc(c.name)}</div><div class="val">${c.value?esc(c.value):'<span class="muted">not measured</span>'}</div>
      <div class="note">${esc(c.note||'')}</div></div>`).join('')+`</div>`;}

  h+=`<div class="grid2" style="margin-top:1rem"><div>`;
  if(d.overlay_url){h+=d.media_allowed?`<video controls preload="metadata" src="${d.overlay_url}"></video>`:
      `<p class="muted">The annotated replay is only shown on the device itself.</p>`;}
  if(r&&r.recording_feedback&&r.recording_feedback.length){
    h+=`<h3>Recording feedback</h3>`+r.recording_feedback.map(f=>`<div class="fb ${esc(f.severity)}">
      <div class="t">${esc(f.title)} <span class="muted" style="font-weight:400">· ${esc(f.severity)}</span></div>
      <div class="d">${esc(f.detail)}</div>${f.fix?`<div class="f"><b>Fix:</b> ${esc(f.fix)}</div>`:''}</div>`).join('');}
  if(r&&r.flags&&r.flags.length){
    h+=`<h3>Flags</h3>`+r.flags.map(f=>`<div class="fb ${f.severity==='high'?'blocker':f.severity==='moderate'?'major':'minor'}">
      <div class="t">${esc(f.code)} <span class="muted" style="font-weight:400">· ${esc(f.severity)}</span></div>
      <div class="d">${esc(f.message)}</div></div>`).join('');}
  if(r&&r.unavailable&&Object.keys(r.unavailable).length){
    h+=`<h3>Why some measures are missing</h3><dl>`+Object.entries(r.unavailable).map(([k,v])=>
      `<dt>${esc(k)}</dt><dd class="muted">${esc(v)}</dd>`).join('')+`</dl>`;}
  h+=`</div><div>`;

  // facts
  const m=(r&&r.metrics)||{}, rec=(r&&r.recorded)||{}, proc=(r&&r.processing)||{}, idn=(r&&r.identity)||{};
  const facts=[
    ['Length',dur(j.duration_s)],['Frames',j.frames!=null?`${j.frames}${j.dropped_frames?` (${j.dropped_frames} dropped)`:''}`:''],
    ['Camera',j.camera?`${j.camera.width}×${j.camera.height} @ ${j.camera.fps} fps`:''],
    ['Measured fps',rec.fps?rec.fps.toFixed(1):''],['Trigger',j.trigger],
    ['View',s&&s.view],['Quality',s&&s.quality_score!=null?s.quality_score.toFixed(2)+(s.low_confidence?' (low confidence)':''):''],
    ['Strides',m.n_strides_valid!=null?`${m.n_strides_valid} valid of ${m.n_strides_total}`:''],['Passes',m.n_passes],
    ['Stride time',m.stride_time_mean_s!=null?`${m.stride_time_mean_s.toFixed(2)} ± ${(m.stride_time_sd_s||0).toFixed(2)} s`:''],
    ['Gait events',r?r.n_events:''],
    ['Speed from',proc.geometry&&proc.geometry.speed_from],['Lens correction',proc.geometry?(proc.geometry.lens?'applied':'none'):''],
    ['Analysed on',j.processed_on],['Analysis time',j.analysis_s!=null?dur(j.analysis_s):''],
    ['Pose model',r&&r.device&&r.device.pose_model],['Algorithm',r&&r.algo_version],
    ['Faces kept',idn.faces?`${idn.faces.length}${idn.faces.length?' (best score '+Math.max(...idn.faces.map(f=>f.score||0)).toFixed(2)+')':''}`:''],
    ['Body signature',idn.signature&&idn.signature.body?Object.entries(idn.signature.body).filter(([,v])=>v!=null).map(([k,v])=>`${k.replace(/_/g,' ')} ${v}`).join(', '):''],
    ['Server walk',j.server&&j.server.walk_id],['Upload attempts',j.attempts||''],
  ].filter(([,v])=>v!==''&&v!=null&&v!==undefined);
  h+=`<h3 style="margin-top:0">Details</h3><dl>`+facts.map(([k,v])=>`<dt>${k}</dt><dd>${esc(v)}</dd>`).join('')+`</dl>`;
  h+=`<h3>History</h3><ol class="hist">`+(j.history||[]).map(e=>{const extra=Object.entries(e).filter(([k])=>!['at','event'].includes(k))
      .map(([k,v])=>`${k}: ${typeof v==='number'?(+v).toFixed(1):v}`).join(', ');
      return `<li><b>${esc(e.event)}</b> · ${when(e.at)}${extra?` <span>(${esc(extra)})</span>`:''}</li>`;}).join('')+`</ol>`;
  if(!['recording','processing'].includes(j.state))
    h+=`<div class="actions"><button class="btn danger" onclick="deleteWalk('${esc(j.id)}')">Delete this walk…</button>`+
      (d.job.cloud&&d.job.cloud.synced_at?'<span class="muted">also deletes the cloud copy</span>':'')+`</div>`;
  h+=`<h3>Files</h3><dl>`+d.files.map(f=>`<dt>${esc(f.name)}</dt><dd>${f.mb} MB</dd>`).join('')+`</dl>`;
  if(r&&r.notes&&r.notes.length)h+=`<details style="margin-top:.8rem"><summary>Analysis notes (${r.notes.length})</summary><ul>`+
      r.notes.map(n=>`<li class="muted">${esc(n)}</li>`).join('')+`</ul></details>`;
  if(d.log_tail)h+=`<details style="margin-top:.5rem"><summary>Analysis log (end)</summary><pre>${esc(d.log_tail)}</pre></details>`;
  h+=`</div></div></div>`;
  return h;
}

poll();
if(selected)loadDetail(selected);
</script></body></html>"""
