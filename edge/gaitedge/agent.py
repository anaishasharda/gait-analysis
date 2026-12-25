"""The device service: watch, record, analyse or forward, upload.

Three threads with a strict priority between them:

1. **Camera** (the main thread). Frames go to the trigger and, during a walk,
   to the recorder. It never waits on the others: recording is the one thing
   that cannot be redone later.
2. **Worker**. Takes recorded walks and either analyses them here or marks them
   for the server, per ``processing.mode``. Analysis runs in a separate,
   lower-priority process, for two reasons. The camera thread must win the CPU
   while a walk is being recorded, or frames are lost; and pose estimation is
   a large native library, so a crash or leak in it should cost one job, not
   the service. The worker also holds off while a walk is being recorded.
3. **Uploader**. Sends finished walks, retries with backoff, prunes old files,
   and posts a heartbeat.
4. **Cloud** (only with ``cloud.enabled``). Writes status for the remote
   dashboard, runs the actions it asks for (see remote.py), and carries out
   queued cloud deletions.

A device with no server configured still works: walks are analysed and kept
on the device, ready to be collected or uploaded once a server exists.
"""
from __future__ import annotations

import collections
import json
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

from . import bench
from . import health as health_mod
from .camera import open_source
from .recorder import BackgroundWriter, ClipWriter
from .settings import Settings
from .spool import Job, Spool
from .trigger import make_trigger
from .uploader import UploadError, Uploader, next_retry_delay
from .cloud import CloudError
from .person_groups import PersonAssignments
from .remote import CommandRunner, shared_log_buffer

log = logging.getLogger("gaitedge")

PRUNE_EVERY_S = 600


class Agent:
    def __init__(self, settings: Settings, *, view_only: bool = False):
        self.settings = settings
        #: Maintenance mode: serve stored walks/people and sync the cloud
        #: without opening the camera. Explicit only; a normal run still
        #: fails loudly when the camera cannot open.
        self.view_only = bool(view_only)
        self.spool = Spool(settings.root / "spool")
        self.person_assignments = PersonAssignments(settings.root)
        self.uploader = Uploader(settings)
        #: Held while a job is moved, uploaded or deleted, so a deletion never
        #: races an upload or the worker picking the same job.
        self._job_lock = threading.Lock()
        self.log_buffer = shared_log_buffer()
        self._control = self._load_control()
        self._restart_reason: Optional[str] = None
        self._last_status_push = 0.0
        self._next_people_sync_at = 0.0
        self.cloud = None
        self._cloud_setup_error: Optional[str] = None
        if settings["cloud.enabled"]:
            try:
                from .cloud import CloudSync

                self.cloud = CloudSync(settings)
            except Exception as exc:  # noqa: BLE001 - recording must still work
                self._cloud_setup_error = f"{type(exc).__name__}: {exc}"
                log.error("cloud sync not started: %s", self._cloud_setup_error)
        self.stop = threading.Event()
        self.recording = threading.Event()
        self.clips = 0
        self._status: dict = {"state": "starting"}
        self._child: Optional[subprocess.Popen] = None
        self._preview = None
        self._clip_started: Optional[float] = None
        self._motion: Optional[float] = None
        self._motion_outside: Optional[float] = None
        self._last_result: Optional[str] = None
        #: Clips deleted because no gait could be measured, newest last, for
        #: the walks page (the clips themselves are gone).
        self.discarded: collections.deque = collections.deque(maxlen=50)
        # Recording, for the live view and walks page.
        self._paused_for_disk = False
        self._camera_running = False
        self.last_recording: Optional[dict] = None
        self.too_short = 0          # clips dropped since start: shorter than min_clip_s
        #: Camera picture size, known once the first frame arrives.
        self.frame_size: Optional[tuple[int, int]] = None
        #: A lens calibration in progress (see calibrate_page); recording
        #: pauses while it runs.
        self.lens_session = None
        self.lens_result: Optional[dict] = None
        self._reset_trigger = False
        self._started_wall = time.time()
        self._started_mono = time.monotonic()
        self._last_frame_mono: Optional[float] = None
        self._last_frame_wall: Optional[float] = None
        self._frame_times: collections.deque = collections.deque()
        self._camera_info: Optional[dict] = None
        self._trigger = None
        self._region_points = None
        self._analysis_failures = 0
        self._last_analysis_error: Optional[str] = None
        self._camera_stale_logged = False
        self._health_state = self._load_health_state()
        starts = [float(t) for t in self._health_state.get("recent_starts", [])
                  if self._started_wall - float(t) <= 600]
        starts.append(self._started_wall)
        self._health_state["recent_starts"] = starts
        self._camera_opened_mono: Optional[float] = None
        self._disk_cache = None
        self._last_health_write = 0.0
        self._write_health_state(force=True)
        self._health_cache: Optional[tuple[float, dict]] = None

    # -- service -------------------------------------------------------------
    def run(self, max_clips: Optional[int] = None) -> int:
        _configure_logging()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, lambda *_: self.stop.set())
            except ValueError:
                pass  # not the main thread (tests)

        log.info("gaitedge starting as %s, storage %s", self.settings.device_id,
                 self.settings.root)
        if self.view_only:
            log.warning("view-only mode: camera off, nothing will be recorded; "
                        "stored walks/people and cloud sync remain available")
        for action in self.spool.recover(min_clip_s=float(self.settings["trigger.min_clip_s"])):
            log.info("recovered: %s", action)
        log.info("processing mode: %s", self.processing_mode())
        self._start_preview()

        workers = [threading.Thread(target=self._worker_loop, name="worker", daemon=True),
                   threading.Thread(target=self._upload_loop, name="uploader", daemon=True),
                   threading.Thread(target=self._watchdog_loop, name="watchdog", daemon=True)]
        if self.cloud is not None:
            workers.append(threading.Thread(target=self._cloud_loop, name="cloud",
                                            daemon=True))
        for t in workers:
            t.start()
        try:
            if self.view_only:
                self._write_status("view-only")
                while not self.stop.wait(1.0):
                    pass
            else:
                self._camera_loop(max_clips)
            if not self.view_only and not self.stop.is_set():
                # The camera ended by itself (a replayed file ran out, or the
                # clip limit was reached) rather than by a shutdown signal:
                # finish the queued work instead of abandoning it mid-way.
                self._drain()
        finally:
            self.stop.set()
            if self._child and self._child.poll() is None:
                self._child.terminate()
            for t in workers:
                t.join(timeout=10)
            if self._preview is not None:
                self._preview.close()
            self._write_status("stopped")
        if self._restart_reason:
            # systemd (Restart=always) starts the service again; a non-zero
            # exit makes that explicit in the journal.
            log.warning("exiting for restart: %s", self._restart_reason)
            return 75
        return 0

    def _start_preview(self) -> None:
        s = self.settings
        if not s["preview.enabled"]:
            return
        from . import calibrate_page, people_page, walks_page
        from .preview import Preview

        get_routes, post_routes = calibrate_page.routes(self)
        walks_get, walks_prefix = walks_page.routes(self)
        people_get, people_prefix = people_page.routes(self)
        get_routes.update(walks_get)
        post_routes.update(walks_page.post_routes(self))
        post_routes.update(people_page.post_routes(self))
        get_routes.update(people_get)
        walks_prefix.update(people_prefix)
        try:
            self._preview = Preview(host=str(s["preview.host"]), port=int(s["preview.port"]),
                                    fps=float(s["preview.fps"]), width=int(s["preview.width"]),
                                    status=self._live_status, get_routes=get_routes,
                                    post_routes=post_routes, prefix_routes=walks_prefix,
                                    allow_remote_changes=bool(s["preview.allow_remote_changes"]))
        except OSError as exc:
            # The view is a convenience; a taken port must not stop recording.
            log.warning("live view not started on port %s: %s", s["preview.port"], exc)
            return
        log.info("live view at http://%s:%d/", s["preview.host"], self._preview.port)

    def preview_frame(self):
        return self._preview.latest if self._preview is not None else None

    def start_lens_session(self, pattern) -> None:
        from .lens_session import LensSession

        w, h = self.frame_size
        self.lens_session = LensSession(w, h, pattern)
        self.lens_result = None
        log.info("lens calibration started; recording paused")

    def reset_trigger(self) -> None:
        """Relearn motion from the next frame, after the current clip ends."""
        self._reset_trigger = True

    def end_lens_session(self) -> None:
        if self.lens_session is not None:
            self.lens_session = None
            # The motion model learned a board being waved about; start afresh.
            self._reset_trigger = True
            log.info("lens calibration ended; recording resumed")

    def recording_status(self) -> dict:
        """Whether new walks are being recorded, and if not, why not."""
        s = self.settings
        mode = s["trigger.mode"]
        recording_s = (time.monotonic() - self._clip_started
                       if self._clip_started is not None else None)
        if recording_s is not None:
            now, detail = "recording", "a walk is being recorded"
        elif self.view_only:
            now, detail = "view only", ("camera off by request; stored walks and "
                                        "people can be reviewed and synced, but "
                                        "nothing new is recorded")
        elif not self._camera_running:
            now, detail = "camera off", "the camera is not running"
        elif self.lens_session is not None:
            now, detail = "paused", "lens calibration in progress"
        elif self.recording_paused:
            by = self._control.get("paused_by") or "staff"
            now, detail = "paused", (f"recording paused from the {by}; queued walks "
                                     "are still analysed")
        elif mode == "manual":
            now, detail = "off", ("manual mode: nothing is recorded automatically; "
                                  "queued walks are still analysed")
        elif self._paused_for_disk:
            now, detail = "paused", ("the storage allowance is full of walks not yet "
                                     "uploaded; recording resumes when there is room")
        elif mode == "continuous":
            now, detail = "watching", "continuous mode: fixed-length clips back to back"
        else:
            now, detail = "watching", "waiting for someone to walk through"
        return {
            "mode": mode, "enabled": mode != "manual" and not self.view_only,
            "view_only": self.view_only, "now": now, "detail": detail,
            "paused": self.recording_paused,
            "recording_s": round(recording_s, 1) if recording_s is not None else None,
            "job": self._status.get("job") if recording_s is not None else None,
            "motion": self._motion,
            "motion_outside_region": self._motion_outside,
            "last": self.last_recording,
            "clips_since_start": self.clips, "too_short_since_start": self.too_short,
            "settings": {k: s[f"trigger.{k}"] for k in ("stop_after_s", "min_clip_s",
                                                         "max_clip_s")},
            "camera": {"width": s["camera.width"], "height": s["camera.height"],
                       "fps": s["camera.fps"], "sensor_mode": s["camera.sensor_mode"]},
        }

    def _live_status(self) -> dict:
        recording_s = (time.monotonic() - self._clip_started
                       if self._clip_started is not None else None)
        return {"device": self.settings.device_id, "state": self._status.get("state"),
                "recording": recording_s is not None,
                "recording_s": recording_s or 0.0, "motion": self._motion,
                "queue": self.spool.counts(), "last_result": self._last_result,
                "calibrating": self.lens_session is not None,
                "health": self.health_status(),
                "recording_status": self.recording_status()}

    def _drain(self, timeout_s: float = 3600.0) -> None:
        """Wait until nothing is waiting to be processed or sent."""
        log.info("camera finished; completing queued work")
        deadline = time.time() + timeout_s
        waiting = ("pending", "processing") + (("upload",) if self.delivers else ())
        while not self.stop.is_set() and time.time() < deadline:
            counts = self.spool.counts()
            if not any(counts[s] for s in waiting) and not self.recording.is_set():
                return
            # Uploads waiting out a long retry backoff would hold this open;
            # they stay queued for the next start instead.
            retrying = [j for j in self.spool.jobs("upload")
                        if float(j.data.get("next_attempt_at", 0)) > time.time() + 30]
            if retrying and not any(counts[s] for s in ("pending", "processing")) \
                    and len(retrying) == counts["upload"]:
                log.info("%d uploads waiting to retry; left queued", len(retrying))
                return
            self.stop.wait(1.0)

    def processing_mode(self) -> str:
        """local or remote, resolving ``auto`` from the last benchmark."""
        mode = self.settings["processing.mode"]
        if mode != "auto":
            return mode
        latest = bench.load_latest(self.settings)
        if latest and latest.get("recommendation", {}).get("mode") in ("local", "remote"):
            return latest["recommendation"]["mode"]
        # No benchmark yet. Without a server there is nowhere else to send
        # walks, so analyse here; with one, send them until a benchmark
        # shows this device can keep up.
        log.warning("no benchmark found; run `gaitedge bench` once on this device")
        return "remote" if self.uploader.configured else "local"

    # -- camera --------------------------------------------------------------
    def _camera_loop(self, max_clips: Optional[int]) -> None:
        s = self.settings
        source = open_source(s)
        log.info("camera %s: %dx%d @ %g fps", s["camera.backend"], source.width,
                 source.height, source.fps)
        trigger = self._make_trigger()
        self._trigger = trigger
        self._camera_info = {"backend": s["camera.backend"], "width": source.width,
                             "height": source.height, "fps": source.fps,
                             "configured_width": s["camera.width"],
                             "configured_height": s["camera.height"],
                             "configured_fps": s["camera.fps"],
                             "sensor_mode": s["camera.sensor_mode"],
                             "rotate": s["camera.rotate"]}
        writer: Optional[BackgroundWriter] = None
        job: Optional[Job] = None
        self._paused_for_disk = False
        self._camera_opened_mono = time.monotonic()
        self._camera_running = True
        try:
            for image, t in source.frames():
                if self.stop.is_set():
                    break
                now_mono = time.monotonic()
                self._last_frame_mono = now_mono
                self._last_frame_wall = time.time()
                self._camera_stale_logged = False
                self._frame_times.append(now_mono)
                while self._frame_times and now_mono - self._frame_times[0] > 10:
                    self._frame_times.popleft()
                if self.frame_size is None:
                    self.frame_size = (int(image.shape[1]), int(image.shape[0]))
                session = self.lens_session
                if session is not None:
                    if writer is not None:
                        self._close_clip(job, writer, "lens calibration started")
                        writer, job = None, None
                    session.offer(image)
                    if self._preview is not None:
                        status = session.status()
                        self._preview.offer(
                            image, banner=f"LENS CALIBRATION  {status['views']} views, "
                                          f"{status['coverage']:.0%} covered - {status['hint']}",
                            draw=lambda img, scale, c=session.last_corners: _draw_board(
                                img, c, scale))
                    continue
                if self._reset_trigger and writer is None:
                    trigger = self._make_trigger()
                    self._trigger = trigger
                    self._reset_trigger = False
                event = trigger.feed(image, t)
                self._motion = getattr(trigger, "last_moving_frac", None)
                self._motion_outside = getattr(
                    trigger, "last_outside_moving_frac", None)
                if (self._motion is not None
                        and self._motion >= float(s["trigger.min_moving_frac"])):
                    self._health_state["last_motion_at"] = time.time()
                    self._write_health_state()
                if self._preview is not None:
                    region_points = getattr(trigger, "region_points", ())
                    self._preview.offer(
                        image, motion=self._motion, recording_s=(
                            time.monotonic() - self._clip_started
                            if self._clip_started is not None else None),
                        draw=(lambda img, scale, pts=region_points:
                              _draw_motion_region(img, scale, pts))
                        if region_points else None)
                if self.recording_paused and writer is not None:
                    self._close_clip(job, writer, "recording paused")
                    writer, job = None, None
                if event.kind == "start":
                    if self.recording_paused:
                        continue
                    if self.spool.full(float(s["storage.max_disk_gb"])):
                        if not self._paused_for_disk:
                            log.error("disk allowance full of undelivered walks; "
                                      "not recording until some are uploaded")
                            self._paused_for_disk = True
                        continue
                    self._paused_for_disk = False
                    job, writer = self._open_clip(source, event.reason)
                if writer is not None:
                    for frame, ft in event.frames:
                        writer.write(frame, ft)
                if event.kind == "stop" and writer is not None:
                    self._close_clip(job, writer, event.reason)
                    writer, job = None, None
                    self.clips += 1
                    if max_clips and self.clips >= max_clips:
                        break
            final = trigger.flush()
            if final is not None and writer is not None:
                self._close_clip(job, writer, final.reason)
                writer, job = None, None
                self.clips += 1
        finally:
            self._camera_running = False
            if writer is not None:
                self._close_clip(job, writer, "shutdown")
            source.close()

    def _make_trigger(self):
        from . import geometry

        region_points = None
        try:
            width = int(self.settings["camera.width"])
            height = int(self.settings["camera.height"])
            if int(self.settings["camera.rotate"]) in (90, 270):
                width, height = height, width
            region = geometry.effective_motion_region(self.settings, width, height)
            if region is not None:
                region_points = region.points
                log.info("motion region: %s", region.describe())
        except Exception as exc:  # noqa: BLE001
            log.warning("motion region not used: %s", exc)
        self._region_points = region_points
        return make_trigger(
            self.settings, float(self.settings["camera.fps"]),
            region_points=region_points)

    def _open_clip(self, source, reason: str):
        s = self.settings
        job = self.spool.new_job(s.device_id, trigger=reason,
                                 camera={"width": source.width, "height": source.height,
                                         "fps": float(s["camera.fps"])})
        blackout = (getattr(self, "_region_points", None)
                    if s.get("record.blackout_outside_motion_region", True) else None)
        writer = BackgroundWriter(ClipWriter(
            job.clip, source.width, source.height, fps=float(s["camera.fps"]),
            codec=s["record.codec"], crf=int(s["record.crf"]),
            preset=str(s["record.preset"]), blackout_polygon=blackout,
        ))
        self.recording.set()
        self._clip_started = time.monotonic()
        self._write_status("recording", job=job.id)
        log.info("recording %s (%s)", job.id, reason)
        return job, writer

    def _close_clip(self, job: Job, writer: BackgroundWriter, reason: str) -> None:
        try:
            writer.close()
            duration = writer.writer.duration_s
            job.data.update(duration_s=round(duration, 2), frames=writer.writer.frames,
                            dropped_frames=writer.dropped)
            self.last_recording = {"id": job.id, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                   "duration_s": round(duration, 1), "reason": reason,
                                   "kept": True}
            if duration < float(self.settings["trigger.min_clip_s"]):
                log.info("discarding %s: %.1f s is too short to be a walk", job.id, duration)
                self.last_recording["kept"] = False
                self.too_short += 1
                shutil.rmtree(job.dir, ignore_errors=True)
                return
            if writer.dropped:
                log.warning("%s: %d frames dropped while recording (CPU too slow?)",
                            job.id, writer.dropped)
            self.spool.move(job, "pending", "recorded", reason=reason, seconds=duration)
            log.info("recorded %s: %.1f s, %d frames", job.id, duration, writer.writer.frames)
        except Exception as exc:  # noqa: BLE001
            log.exception("recording %s failed", job.id)
            job.data["error"] = str(exc)
            self.spool.move(job, "failed", "recording failed", error=str(exc))
        finally:
            self.recording.clear()
            self._clip_started = None
            self._write_status("watching")

    # -- worker --------------------------------------------------------------
    def _worker_loop(self) -> None:
        while not self.stop.is_set():
            # Analysis waits while a walk is being recorded: the recorder needs
            # every core it can get to keep up with the camera.
            if self.recording.is_set():
                self.stop.wait(1.0)
                continue
            job = self.spool.next("pending")
            if job is None:
                self.stop.wait(2.0)
                continue
            try:
                self._handle(job)
            except Exception as exc:  # noqa: BLE001
                log.exception("job %s failed", job.id)
                job.data["error"] = str(exc)
                self.spool.move(job, "failed", "processing failed", error=str(exc))

    def _handle(self, job: Job) -> None:
        mode = self.processing_mode()
        with self._job_lock:
            if not job.dir.is_dir():
                return              # deleted while it waited
            if mode == "remote":
                job.data["processed_on"] = "server"
                self.spool.move(job, "upload", "queued for server analysis")
                return
            self.spool.move(job, "processing", "analysis started")
        started = time.time()
        ok = self._analyse_in_child(job)
        if self.stop.is_set():
            return  # left in processing; recovered on the next start
        if not ok:
            attempts = int(job.data.get("analysis_attempts", 0)) + 1
            job.data["analysis_attempts"] = attempts
            self._analysis_failures += 1
            self._last_analysis_error = (
                f"{job.id}: analysis failed or timed out (attempt {attempts})")
            max_attempts = int(self.settings["health.max_analysis_attempts"])
            if attempts < max_attempts:
                job.note("analysis failed; will retry", attempts=attempts)
                job.save()
                self.spool.move(job, "pending", "analysis retry queued",
                                attempts=attempts)
                log.warning("%s analysis failed; retry %d of %d queued",
                            job.id, attempts + 1, max_attempts)
                return
            raise RuntimeError(
                f"analysis failed {attempts} times; quarantined in failed")

        result = json.loads((job.dir / "result.json").read_text(encoding="utf-8"))
        job.data["processed_on"] = "device"
        job.data["analysis_s"] = round(time.time() - started, 1)
        job.data["summary"] = result.get("summary")
        if not result["summary"]["is_walk"]:
            headline = result["summary"]["headline"]
            if self.settings["storage.keep_non_walk"]:
                log.info("%s: no measurable walk (%s); kept in failed", job.id, headline)
                self.spool.move(job, "failed", "no measurable walk", headline=headline)
                return
            log.info("%s: no measurable walk (%s); discarded", job.id, headline)
            self.discarded.append({
                "id": job.id, "created_at": job.data.get("created_at"),
                "duration_s": job.data.get("duration_s"),
                "headline": headline,
                "analysis_s": job.data["analysis_s"],
                "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            shutil.rmtree(job.dir, ignore_errors=True)
            return
        self._health_state["last_walk_at"] = time.time()
        self._write_health_state(force=True)
        log.info("%s analysed in %.0f s: %s", job.id, job.data["analysis_s"],
                 result["summary"]["headline"])
        self._last_result = f"{time.strftime('%H:%M')} {result['summary']['headline']}"
        target = "upload" if self.delivers else "done"
        self.spool.move(job, target, "analysed on device")

    def _analyse_in_child(self, job: Job) -> bool:
        cmd = [sys.executable, "-m", "gaitedge"]
        if self.settings.source:
            cmd += ["--config", str(self.settings.source)]
        cmd += ["process", str(job.clip), "--out", str(job.dir)]
        if not self.settings["processing.make_overlay"]:
            cmd.append("--no-overlay")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [
            str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")]))
        kwargs = {}
        if hasattr(os, "nice"):
            kwargs["preexec_fn"] = lambda: os.nice(10)
        with open(job.dir / "analysis.log", "w", encoding="utf-8") as logfile:
            self._child = subprocess.Popen(cmd, stdout=logfile, stderr=subprocess.STDOUT,
                                           env=env, **kwargs)
            deadline = time.monotonic() + float(
                self.settings["health.analysis_timeout_s"])
            while self._child.poll() is None:
                if self.stop.wait(1.0):
                    self._child.terminate()
                    return False
                if time.monotonic() >= deadline:
                    log.error("analysis of %s timed out after %.0f s; killing it",
                              job.id, float(self.settings["health.analysis_timeout_s"]))
                    self._child.terminate()
                    try:
                        self._child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self._child.kill()
                        self._child.wait(timeout=10)
                    return False
        return self._child.returncode == 0 and (job.dir / "result.json").exists()

    # -- uploader --------------------------------------------------------------
    def _upload_loop(self) -> None:
        last_heartbeat = last_prune = 0.0
        while not self.stop.is_set():
            now = time.time()
            if now - last_prune > PRUNE_EVERY_S:
                last_prune = now
                removed = self.spool.prune(max_gb=float(self.settings["storage.max_disk_gb"]),
                                           keep_days=float(self.settings["storage.keep_days"]))
                if removed:
                    log.info("pruned %d finished jobs", len(removed))
            if (time.monotonic() - self._started_mono
                    >= float(self.settings["health.startup_grace_s"])
                    and now - last_heartbeat > float(self.settings["health.heartbeat_s"])):
                last_heartbeat = now
                heartbeat = self._heartbeat()
                self._write_status(self._status.get("state", "watching"),
                                   health=heartbeat["health"])
                self.uploader.heartbeat(heartbeat)
                self._ping_health(heartbeat["health"])
            job = self.spool.next("upload") if self.delivers else None
            if job is None:
                self.stop.wait(3.0)
                continue
            self._upload(job)

    @property
    def delivers(self) -> bool:
        """Whether finished walks go anywhere (a server, the cloud, or both)."""
        return bool(self.uploader.configured or self.cloud is not None)

    def _upload(self, job: Job) -> None:
        with self._job_lock:
            if not job.dir.is_dir():
                return              # deleted while it waited
            self._upload_locked(job)

    def _upload_locked(self, job: Job) -> None:
        try:
            if (self.cloud is not None and job.data.get("processed_on") == "device"
                    and not (job.data.get("cloud") or {}).get("synced_at")):
                job.data["cloud"] = self.cloud.sync_walk(job)
                job.note("sent to the cloud")
                job.save()
            reply = self.uploader.send_walk(job) if self.uploader.configured else {}
        except (UploadError, CloudError) as exc:
            if isinstance(exc, CloudError):
                self.cloud.failed(exc)
            job.data["attempts"] = int(job.data.get("attempts", 0)) + 1
            if isinstance(exc, UploadError) and exc.permanent:
                log.error("%s rejected by server: %s", job.id, exc)
                self.spool.move(job, "failed", "rejected by server", error=str(exc))
                return
            delay = next_retry_delay(job.data["attempts"], self.settings)
            job.data["next_attempt_at"] = time.time() + delay
            job.note("upload failed, will retry", error=str(exc), retry_in_s=delay)
            job.save()
            log.warning("%s upload failed (%s); retrying in %.0f s", job.id, exc, delay)
            return
        if self.uploader.configured:
            job.data["server"] = reply
        if not self.settings["storage.keep_raw_after_upload"]:
            # Delivered; the raw footage of a person does not need to stay on
            # a device on a corridor wall.
            job.clip.unlink(missing_ok=True)
        self.spool.move(job, "done", "uploaded", walk_id=reply.get("walk_id"))
        log.info("%s uploaded", job.id)

    # -- managing stored walks (walks page and dashboard) ----------------------
    def _find_job(self, job_id: str) -> Optional[Job]:
        for state in ("recording", "pending", "processing", "upload", "done", "failed"):
            folder = self.spool.root / state / job_id
            if folder.is_dir():
                data = {"id": job_id}
                try:
                    data = json.loads((folder / "job.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
                return Job(folder, data)
        return None

    def _locked(self):
        if not self._job_lock.acquire(timeout=120):
            raise RuntimeError("the device is busy uploading; try again in a minute")
        return self._job_lock

    def confirm_person_group(self, job_ids, display_name=None, room=None) -> dict:
        """Confirm a suggested local group for the staff dashboard.

        The caller supplies walk ids from the local people page. This does
        not decide who is who: it records the human confirmation and queues
        already-synced walks to sync again with the pseudonymous group id.
        """
        if not isinstance(job_ids, (list, tuple)) or not job_ids:
            raise ValueError("no walk ids given")
        ids = []
        for job_id in job_ids:
            if not isinstance(job_id, str) or not job_id or "/" in job_id \
                    or "\\" in job_id or job_id.startswith("."):
                raise ValueError("not a walk id")
            if job_id not in ids:
                ids.append(job_id)
        lock = self._locked()
        try:
            for job_id in ids:
                job = self._find_job(job_id)
                if job is None or not (job.dir / "result.json").is_file():
                    raise LookupError(f"walk {job_id} is not an analysed walk on this device")
            group_id, created = self.person_assignments.confirm(
                ids, display_name=display_name, room=room)
            queued = 0
            if self.cloud is not None:
                for job_id in ids:
                    job = self._find_job(job_id)
                    if job is None or job.state != "done":
                        continue
                    if job.data.get("processed_on") != "device":
                        continue
                    cloud = dict(job.data.get("cloud") or {})
                    if cloud.pop("synced_at", None) is not None:
                        job.data["cloud"] = cloud
                        job.data["next_attempt_at"] = 0
                        job.save()
                    self.spool.move(job, "upload", "queued to sync confirmed person group")
                    queued += 1
        finally:
            lock.release()
        log.info("person group %s confirmed for %d walk(s); %d queued to resync",
                 group_id, len(ids), queued)
        group = self.person_assignments.groups().get(group_id) or {}
        return {"person_group_id": group_id, "created": created,
                "walks": len(ids), "queued": queued,
                "display_name": group.get("display_name"),
                "room": group.get("room"),
                "cloud_enabled": self.cloud is not None}

    def delete_walk(self, job_id: str) -> str:
        """Delete one walk here and, when the cloud is on, there too."""
        if not job_id or "/" in job_id or "\\" in job_id or job_id.startswith("."):
            raise ValueError("not a walk id")
        lock = self._locked()
        try:
            job = self._find_job(job_id)
            public_id = None
            if job is not None:
                if job.state == "recording":
                    raise RuntimeError("this walk is being recorded; delete it when it ends")
                if job.state == "processing":
                    raise RuntimeError("this walk is being analysed; delete it when that ends")
                public_id = ((job.data.get("cloud") or {}).get("video") or {}).get(
                    "public_id") or (job.data.get("cloud") or {}).get("public_id")
                shutil.rmtree(job.dir, ignore_errors=True)
            if self.cloud is not None:
                self.cloud.queue_deletion(job_id, public_id)
        finally:
            lock.release()
        log.info("walk %s deleted%s", job_id, " (cloud copy queued for deletion)"
                 if self.cloud is not None else "")
        self._health_cache = None
        self._disk_cache = None
        if job is None and self.cloud is None:
            raise LookupError("no such walk on this device")
        self.person_assignments.remove_walks([job_id])
        where = "on the device" if job is not None else "(not on the device)"
        return (f"deleted {where}" + ("; cloud copy is being deleted"
                                      if self.cloud is not None else ""))

    def delete_walks(self, job_ids) -> str:
        """Delete a named set of walks, e.g. every walk in a people group.

        The caller supplies the walk ids: this does not decide who is who.
        Invalid ids stop the batch before anything is deleted. Walks being
        recorded or analysed, and walks already gone when the cloud is off,
        are reported as skipped rather than stopping the rest.
        """
        if not isinstance(job_ids, (list, tuple)) or not job_ids:
            raise ValueError("no walk ids given")
        if len(job_ids) > 500:
            raise ValueError("too many walk ids (500 at most)")
        ids = []
        for job_id in job_ids:
            if not isinstance(job_id, str) or not job_id or "/" in job_id \
                    or "\\" in job_id or job_id.startswith("."):
                raise ValueError("not a walk id")
            if job_id not in ids:
                ids.append(job_id)
        deleted = skipped = 0
        last_error: Optional[Exception] = None
        for job_id in ids:
            try:
                self.delete_walk(job_id)
                deleted += 1
            except (LookupError, RuntimeError) as exc:
                skipped += 1
                last_error = exc
        if deleted == 0 and last_error is not None:
            raise last_error
        text = f"{deleted} walk(s) deleted"
        if skipped:
            text += f"; {skipped} skipped ({last_error})"
        if self.cloud is not None:
            text += "; cloud copies are being deleted"
        log.warning("batch walk deletion: %s", text)
        return text

    def delete_ungrouped_walks(self, job_ids) -> str:
        """Delete named walks only if they are still ungrouped on this device.

        The dashboard supplies ids it saw as ungrouped. Rechecking here
        protects a walk staff confirmed into a person group after the
        dashboard page loaded or while the command waited offline.
        """
        if not isinstance(job_ids, (list, tuple)) or not job_ids:
            raise ValueError("no walk ids given")
        if len(job_ids) > 500:
            raise ValueError("too many walk ids (500 at most)")
        ids = []
        for job_id in job_ids:
            if not isinstance(job_id, str) or not job_id or "/" in job_id \
                    or "\\" in job_id or job_id.startswith("."):
                raise ValueError("not a walk id")
            if job_id not in ids:
                ids.append(job_id)
        ungrouped = [job_id for job_id in ids
                     if self.person_assignments.assignment_for(job_id) is None]
        grouped = len(ids) - len(ungrouped)
        if not ungrouped:
            return f"0 walk(s) deleted; {grouped} grouped walk(s) kept"
        text = self.delete_walks(ungrouped)
        if grouped:
            text += f"; {grouped} grouped walk(s) kept"
        return text

    def delete_failed_walks(self) -> str:
        """Delete only walks in the failed state, preserving usable walks."""
        lock = self._locked()
        try:
            jobs = self.spool.jobs("failed")
            ids = [job.id for job in jobs]
            for job in jobs:
                public_id = ((job.data.get("cloud") or {}).get("video") or {}).get(
                    "public_id") or (job.data.get("cloud") or {}).get("public_id")
                shutil.rmtree(job.dir, ignore_errors=True)
                if self.cloud is not None:
                    self.cloud.queue_deletion(job.id, public_id)
        finally:
            lock.release()
        if ids:
            self.person_assignments.remove_walks(ids)
        self._health_cache = None
        self._disk_cache = None
        log.warning("failed walks deleted: %d", len(ids))
        text = f"{len(ids)} failed walk(s) deleted on the device"
        if self.cloud is not None and ids:
            text += "; any cloud copies are being deleted"
        return text

    def clear_walks(self) -> str:
        """Delete every stored walk not being recorded or analysed right now.

        Calibration, settings and the people page's settings are kept.
        """
        lock = self._locked()
        try:
            removed = skipped = 0
            for state in ("pending", "upload", "done", "failed"):
                for job in self.spool.jobs(state):
                    shutil.rmtree(job.dir, ignore_errors=True)
                    removed += 1
            skipped = len(self.spool.jobs("recording")) + len(self.spool.jobs("processing"))
            self.discarded.clear()
            self.person_assignments.clear()
            if self.cloud is not None:
                self.cloud.queue_deletion(None, everything=True)
        finally:
            lock.release()
        self._health_cache = None
        self._disk_cache = None
        log.warning("all stored walks cleared (%d deleted, %d in progress kept)",
                    removed, skipped)
        text = f"{removed} walk(s) deleted on the device"
        if skipped:
            text += f"; {skipped} being recorded or analysed were kept"
        if self.cloud is not None:
            text += "; all cloud copies are being deleted"
        return text

    def retry_uploads(self) -> int:
        n = 0
        for job in self.spool.jobs("upload"):
            if job.data.get("next_attempt_at"):
                job.data["next_attempt_at"] = 0
                job.save()
                n += 1
        return n

    def queue_existing_for_cloud(self) -> int:
        """Send walks analysed before the cloud was set up."""
        if self.cloud is None:
            raise RuntimeError("cloud sync is not enabled on this device")
        n = 0
        locked = []
        lock = self._locked()
        try:
            for job in self.spool.jobs("done"):
                if (job.data.get("processed_on") == "device"
                        and not (job.data.get("cloud") or {}).get("synced_at")
                        and (job.dir / "result.json").exists()):
                    try:
                        self.spool.move(job, "upload", "queued for the cloud")
                    except OSError as exc:
                        locked.append(job.id)
                        log.warning("could not queue %s for cloud: %s", job.id, exc)
                    else:
                        n += 1
        finally:
            lock.release()
        if locked:
            raise RuntimeError(
                f"{n} stored walk(s) queued; {len(locked)} could not be moved "
                f"because a file is open or locked ({', '.join(locked)}). "
                "Close any replay or folder window for those walks and try again.")
        return n

    # -- control ---------------------------------------------------------------
    @property
    def recording_paused(self) -> bool:
        return bool(self._control.get("recording_paused"))

    def set_recording_paused(self, paused: bool, *, by: str = "walks page") -> None:
        self._control.update(recording_paused=bool(paused), paused_by=by if paused else None,
                             changed_at=time.time())
        self._save_control()
        log.warning("recording %s from the %s", "paused" if paused else "resumed", by)
        self._health_cache = None

    def request_restart(self, reason: str) -> None:
        self._restart_reason = reason
        self.stop.set()

    def _load_control(self) -> dict:
        try:
            data = json.loads((self.settings.root / "control.json").read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_control(self) -> None:
        try:
            self.settings.root.mkdir(parents=True, exist_ok=True)
            path = self.settings.root / "control.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._control), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            log.warning("could not save control.json; pause will not survive a restart")

    # -- cloud -----------------------------------------------------------------
    def _cloud_loop(self) -> None:
        runner = CommandRunner(self, self.cloud)
        poll_s = float(self.settings["cloud.poll_s"])
        last_logged: dict[str, float] = {}

        def report(what: str, exc: Exception) -> None:
            self.cloud.failed(exc)
            now = time.time()
            if now - last_logged.get(what, 0) > 600:      # once per 10 minutes
                last_logged[what] = now
                log.warning("cloud %s failed: %s", what, exc)

        while not self.stop.is_set():
            try:
                self.push_cloud_status()
            except CloudError as exc:
                report("status", exc)
            try:
                runner.run_pending()
            except CloudError as exc:
                report("commands", exc)
            try:
                self.sync_people_periodically()
            except CloudError as exc:
                report("people sync", exc)
            try:
                if self.cloud.process_deletions():
                    self._health_cache = None
            except CloudError as exc:
                report("deletion", exc)
            self.stop.wait(poll_s)

    def sync_people_periodically(self, now: Optional[float] = None) -> bool:
        """Rebuild person summaries at startup, then hourly by default.

        Baseline good days count only after the local day ends. Without a
        periodic rebuild, a continuously running hallway service would keep
        yesterday's summary until another walk happened to sync.
        """
        if self.cloud is None:
            return False
        now = time.monotonic() if now is None else now
        if now < self._next_people_sync_at:
            return False
        try:
            self.cloud.sync_people()
        except CloudError:
            # Retry in 10 minutes, not every cloud poll, while offline.
            self._next_people_sync_at = now + 600
            raise
        interval = float(self.settings.get("cloud.people_sync_s", 3600))
        self._next_people_sync_at = now + max(60.0, interval)
        return True

    def push_cloud_status(self, force: bool = False) -> None:
        if self.cloud is None:
            return
        now = time.time()
        if not force and now - self._last_status_push < float(self.settings["cloud.status_s"]):
            return
        heartbeat = self._heartbeat()
        heartbeat["recording"] = self.recording_status()
        heartbeat["recording"].pop("last", None)
        self.cloud.push_status(heartbeat)
        self._last_status_push = now

    # -- health ----------------------------------------------------------------
    def _load_health_state(self) -> dict:
        path = self.settings.root / "health.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("first_seen_at", time.time())
                return data
        except (OSError, ValueError):
            pass
        return {"first_seen_at": time.time(), "last_motion_at": None,
                "last_walk_at": None}

    def _write_health_state(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_health_write < 60:
            return
        self._last_health_write = now
        try:
            self.settings.root.mkdir(parents=True, exist_ok=True)
            path = self.settings.root / "health.json"
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self._health_state), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass

    def _watchdog_loop(self) -> None:
        while not self.stop.wait(1.0):
            if not self._camera_running:
                continue
            if self.settings["camera.backend"] == "file":
                continue
            reference = self._last_frame_mono or self._camera_opened_mono
            if reference is None:
                continue
            age = time.monotonic() - reference
            stale_s = float(self.settings["health.camera_stale_s"])
            if self._last_frame_mono is None:
                stale_s += 30  # startup grace for a camera that never frames
            if age <= stale_s:
                continue
            if not self._camera_stale_logged:
                log.error("camera stale: no frame for %.0f s", age)
                self._camera_stale_logged = True
                self._write_status("camera stale", health=self.health_status())
            if self.settings["health.camera_stale_action"] == "restart":
                # Depends on systemd's default KillMode=control-group to stop
                # any analysis child with the service; an in-progress clip is
                # recovered from the spool on the next start.
                log.error("exiting so the service manager restarts gaitedge")
                os._exit(70)

    def health_status(self, now_wall: Optional[float] = None,
                      now_mono: Optional[float] = None) -> dict:
        now_wall = time.time() if now_wall is None else now_wall
        now_mono = time.monotonic() if now_mono is None else now_mono
        # The live view polls status every second; disk and queue scans are
        # not free on a Pi with many stored walks.
        if (self._health_cache is not None
                and now_mono - self._health_cache[0] < 5):
            return self._health_cache[1]
        issues = []
        frame_age = (now_mono - self._last_frame_mono
                     if self._last_frame_mono is not None else None)
        stale_s = float(self.settings["health.camera_stale_s"])
        if self._camera_running and frame_age is not None and frame_age > stale_s:
            issues.append(health_mod.issue(
                "camera_stale", "error",
                f"no camera frame for {frame_age:.0f} s"))
        elif (self._camera_running and frame_age is None
              and self._camera_opened_mono is not None
              and now_mono - self._camera_opened_mono > stale_s + 30):
            issues.append(health_mod.issue(
                "camera_stale", "error",
                "camera opened but has never delivered a frame"))
        elif self.view_only:
            issues.append(health_mod.issue(
                "view_only", "warning",
                "view-only mode: camera off by request, nothing is being recorded"))
        elif not self._camera_running:
            uptime = now_mono - self._started_mono
            if uptime > float(self.settings["health.startup_grace_s"]):
                issues.append(health_mod.issue(
                    "camera_off", "error", "camera is not running"))
            elif self._status.get("state") != "starting":
                issues.append(health_mod.issue(
                    "camera_off", "warning", "camera is not running"))
        recent_starts = [float(t) for t in self._health_state.get("recent_starts", [])
                         if now_wall - float(t) <= 600]
        if len(recent_starts) >= 3:
            issues.append(health_mod.issue(
                "restart_loop", "error",
                f"service restarting repeatedly ({len(recent_starts)} starts in 10 minutes)"))

        actual_fps = None
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            if span > 0:
                actual_fps = (len(self._frame_times) - 1) / span
        camera = dict(self._camera_info or {})
        camera.update({"frame_age_s": round(frame_age, 1) if frame_age is not None else None,
                       "actual_fps": round(actual_fps, 1) if actual_fps else None,
                       "last_frame_at": _iso(self._last_frame_wall)})
        configured_fps = float(self.settings["camera.fps"])
        if actual_fps and actual_fps < 0.9 * configured_fps:
            issues.append(health_mod.issue(
                "camera_fps_low", "warning",
                f"camera delivering {actual_fps:.1f} fps, configured {configured_fps:g}"))
        if camera and (camera.get("width") != camera.get("configured_width")
                       or camera.get("height") != camera.get("configured_height")):
            # Rotated cameras legitimately swap width and height.
            if int(self.settings["camera.rotate"]) not in (90, 270):
                issues.append(health_mod.issue(
                    "camera_size_mismatch", "warning",
                    "camera picture size differs from settings"))

        if self._disk_cache is not None and now_mono - self._disk_cache[0] < 60:
            disk_free_gb, disk_used_gb = self._disk_cache[1], self._disk_cache[2]
        else:
            try:
                disk_free_gb = shutil.disk_usage(self.settings.root).free / 1e9
            except OSError:
                disk_free_gb = None
            disk_used_gb = self.spool.disk_used_gb()
            self._disk_cache = (now_mono, disk_free_gb, disk_used_gb)
        if disk_free_gb is not None and disk_free_gb < float(
                self.settings["health.disk_free_min_gb"]):
            issues.append(health_mod.issue(
                "disk_low", "error",
                f"only {disk_free_gb:.1f} GB free on the device"))
        if self._paused_for_disk:
            issues.append(health_mod.issue(
                "recording_paused_disk", "error",
                "recording paused: storage allowance full of undelivered walks"))

        clock = health_mod.clock_synchronized()
        if clock is False:
            issues.append(health_mod.issue(
                "clock_not_synchronized", "warning",
                "device clock is not synchronized; dates and baselines may be wrong"))

        try:
            from . import geometry
            calibration = geometry.describe(self.settings)
        except Exception as exc:  # noqa: BLE001
            calibration = {"error": str(exc)}
        for key, value in calibration.items():
            if isinstance(value, str) and ("not used" in value or "unreadable" in value):
                issues.append(health_mod.issue(
                    f"calibration_{key}", "warning", f"{key}: {value}"))
        if self.recording_paused:
            issues.append(health_mod.issue(
                "recording_paused", "warning",
                f"recording paused from the {self._control.get('paused_by') or 'staff'}"))
        cloud = None
        if self.settings["cloud.enabled"]:
            cloud = {"enabled": True, "error": self._cloud_setup_error}
            if self.cloud is None:
                issues.append(health_mod.issue(
                    "cloud_not_started", "error",
                    f"cloud sync not started: {self._cloud_setup_error}"))
            else:
                cloud.update(last_ok_at=_iso(self.cloud.last_ok_at),
                             error=self.cloud.last_error,
                             pending_deletions=self.cloud.pending_deletions())
                quiet = now_wall - (self.cloud.last_ok_at or self._started_wall)
                if quiet > max(600.0, 5 * float(self.settings["cloud.status_s"])):
                    issues.append(health_mod.issue(
                        "cloud_unreachable", "warning",
                        f"cloud not reached for {quiet / 60:.0f} min"
                        + (f": {self.cloud.last_error}" if self.cloud.last_error else "")))
        if not self.view_only \
                and self.settings.get("record.blackout_outside_motion_region", True) \
                and not getattr(self, "_region_points", None):
            issues.append(health_mod.issue(
                "blackout_no_region", "warning",
                "blackout enabled but no region; full frame is being recorded"))

        counts = self.spool.counts()
        oldest_pending_s = None
        pending = self.spool.jobs("pending") + self.spool.jobs("processing")
        ages = []
        for job in pending:
            created = _parse_time(job.data.get("created_at"))
            if created:
                ages.append(now_wall - created)
        if ages:
            oldest_pending_s = max(ages)
            if oldest_pending_s > 3600:
                issues.append(health_mod.issue(
                    "analysis_backlog", "warning",
                    f"oldest waiting walk is {oldest_pending_s / 3600:.1f} h old"))
        if self._last_analysis_error:
            issues.append(health_mod.issue(
                "analysis_failure", "warning", self._last_analysis_error))

        last_motion = self._health_state.get("last_motion_at")
        no_motion_s = (now_wall - float(last_motion) if last_motion
                       else now_wall - float(self._health_state.get(
                           "first_seen_at", now_wall)))
        alert_s = self.settings.get("health.no_motion_alert_s")
        if alert_s and not self.view_only and self.settings["trigger.mode"] == "motion" \
                and no_motion_s > float(alert_s):
            issues.append(health_mod.issue(
                "no_motion", "warning",
                f"no motion seen for {no_motion_s / 3600:.1f} h"))

        trigger = self._trigger
        result = {
            "status": health_mod.overall(issues),
            "issues": issues,
            "uptime_s": round(now_mono - self._started_mono, 1),
            "camera": camera,
            "disk_free_gb": round(disk_free_gb, 2) if disk_free_gb is not None else None,
            "disk_used_gb": round(disk_used_gb, 2),
            "queue": counts,
            "oldest_pending_s": round(oldest_pending_s, 1) if oldest_pending_s else None,
            "clock_synchronized": clock,
            "calibration": calibration,
            "last_motion_at": _iso(last_motion),
            "no_motion_s": round(no_motion_s, 1),
            "last_walk_at": _iso(self._health_state.get("last_walk_at")),
            "lighting_resets": getattr(trigger, "lighting_resets", 0),
            "possible_camera_bumps": getattr(trigger, "possible_camera_bumps", 0),
            "analysis_failures_since_start": self._analysis_failures,
            "clips_since_start": self.clips,
            "too_short_since_start": self.too_short,
            "recording_paused": self.recording_paused,
            "view_only": self.view_only,
            "cloud": cloud,
        }
        self._health_cache = (now_mono, result)
        return result

    # -- status ----------------------------------------------------------------
    def _heartbeat(self) -> dict:
        from . import __version__

        temp = None
        try:
            temp = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000.0
        except (OSError, ValueError):
            pass
        health = self.health_status()
        return {
            "device": self.settings.describe(),
            "version": __version__,
            "state": self._status.get("state"),
            "view_only": self.view_only,
            "processing_mode": self.processing_mode(),
            "queue": health["queue"],
            "disk_used_gb": health["disk_used_gb"],
            "disk_free_gb": health["disk_free_gb"],
            "cpu_temp_c": temp,
            "health": health,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

    def _ping_health(self, health: dict) -> bool:
        """Ping a Healthchecks-style watcher, if configured.

        This is deliberately separate from the server heartbeat: no upload
        token, no full health payload, no resident data. Serious errors use
        the /fail URL; warnings still ping success so they do not page anyone,
        while the body records the warning status and issue codes for the log.
        """
        base = (self.settings.get("health.ping_url") or "").rstrip("/")
        if not base:
            return False
        if base.endswith("/fail"):
            base = base[:-5]
        url = base + "/fail" if health.get("status") == "error" else base
        codes = ",".join(i.get("code", "") for i in health.get("issues", []))
        body = f"device={self.settings.device_id} status={health.get('status')} issues={codes}"
        try:
            import requests

            response = requests.post(
                url, data=body.encode("utf-8"),
                headers={"Content-Type": "text/plain"},
                timeout=float(self.settings["health.ping_timeout_s"]))
            return response.ok
        except Exception:  # noqa: BLE001 - watcher unreachable is not a device fault
            log.warning("health ping failed", exc_info=True)
            return False

    def _write_status(self, state: str, **extra) -> None:
        self._status = {"state": state, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra}
        try:
            path = self.settings.root / "status.json"
            path.write_text(json.dumps(self._status), encoding="utf-8")
        except OSError:
            pass


def _draw_board(image, corners, scale) -> None:
    from .lens_session import draw_board

    draw_board(image, corners, scale)


def record_once(settings: Settings, *, seconds: float) -> Optional[Job]:
    """Record one clip of ``seconds`` now, ignoring the motion trigger."""
    _configure_logging()
    spool = Spool(settings.root / "spool")
    source = open_source(settings)
    job = spool.new_job(settings.device_id, trigger="manual")
    blackout = None
    if settings.get("record.blackout_outside_motion_region", True):
        try:
            from . import geometry
            region = geometry.effective_motion_region(
                settings, source.width, source.height)
            blackout = region.points if region is not None else None
        except Exception:
            blackout = None
    writer = ClipWriter(job.clip, source.width, source.height,
                        fps=float(settings["camera.fps"]), codec=settings["record.codec"],
                        crf=int(settings["record.crf"]), preset=str(settings["record.preset"]),
                        blackout_polygon=blackout)
    start = None
    try:
        for image, t in source.frames():
            start = t if start is None else start
            writer.write(image, t)
            if t - start >= seconds:
                break
    finally:
        writer.close()
        source.close()
    if writer.frames == 0:
        shutil.rmtree(job.dir, ignore_errors=True)
        return None
    job.data.update(duration_s=round(writer.duration_s, 2), frames=writer.frames)
    return spool.move(job, "pending", "recorded", reason="manual")


def _configure_logging() -> None:
    if logging.getLogger().handlers:
        return
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(threadName)s: %(message)s")


def _draw_motion_region(image, scale: float, points) -> None:
    """Outline the saved motion region on the live preview."""
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    polygon = np.array(
        [(round(x * (width - 1)), round(y * (height - 1))) for x, y in points],
        dtype=np.int32)
    cv2.polylines(image, [polygon], True, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.polylines(image, [polygon], True, (60, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(image, "motion region", tuple(polygon[0] + (8, 24)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 220, 255), 2, cv2.LINE_AA)


def _iso(epoch) -> Optional[str]:
    if not epoch:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(float(epoch)))


def _parse_time(value) -> Optional[float]:
    if not value:
        return None
    try:
        return time.mktime(time.strptime(str(value), "%Y-%m-%dT%H:%M:%S%z"))
    except (ValueError, OverflowError):
        return None
