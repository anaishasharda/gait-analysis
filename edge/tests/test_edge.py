"""The device side: recording, queue, trigger, uploads, and the service loop."""
import json
import threading
import time

import numpy as np
import pytest

from conftest import SAMPLE


# --------------------------------------------------------------------------
# recording keeps the real clock
# --------------------------------------------------------------------------
def _frames(n, w=320, h=180):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    for i in range(n):
        frame = base.copy()
        frame[:, (i * 4) % w:(i * 4) % w + 20] = 255  # something moving
        yield frame


@pytest.mark.parametrize("codec", ["h264", "mjpeg"])
def test_a_dropped_frame_survives_as_a_gap(tmp_path, codec):
    """The point of stamping frames: a lost frame must read back as a gap.

    The gait pipeline rebuilds its clock from these stamps. If the file
    pretended frames were evenly spaced, every stride around a dropped frame
    would be measured short.
    """
    from gaitedge.recorder import ClipWriter
    from gaitscreen.io.video import frame_grid, timed_frames

    path = tmp_path / "clip.mkv"
    writer = ClipWriter(path, 320, 180, fps=60, codec=codec)
    stamps = [i / 60 for i in range(120) if not 50 <= i < 55]   # 5 frames lost
    for frame, t in zip(_frames(len(stamps)), stamps):
        writer.write(frame, t)
    writer.close()

    read = np.array([ms for _, _, ms in timed_frames(path)])
    assert read.size == len(stamps)
    grid = frame_grid(read, container_fps=float(len(read)) / 2)
    assert grid.fps == pytest.approx(60, rel=0.01)
    assert grid.dropped == 5


def test_windows_webcam_uses_directshow_and_sets_mjpg_last(monkeypatch, settings_factory):
    import sys
    import types

    from gaitedge import camera

    calls = []

    class FakeCapture:
        def __init__(self, index, api):
            calls.append(("open", index, api))

        def isOpened(self):
            return True

        def set(self, prop, value):
            calls.append(("set", prop, value))
            return True

        def get(self, prop):
            return {10: 1280, 11: 720, 12: 30}[prop]

    fake_cv2 = types.SimpleNamespace(
        CAP_ANY=0, CAP_DSHOW=700, CAP_PROP_FRAME_WIDTH=10,
        CAP_PROP_FRAME_HEIGHT=11, CAP_PROP_FPS=12, CAP_PROP_FOURCC=13,
        VideoCapture=FakeCapture,
        VideoWriter_fourcc=lambda *chars: "".join(chars))
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setattr(camera, "_is_linux", lambda: False)
    monkeypatch.setattr(camera, "_is_windows", lambda: True)

    settings = settings_factory(camera__backend="opencv", camera__index=1,
                                camera__width=1280, camera__height=720,
                                camera__fps=30)
    source = camera.OpenCVSource(settings)

    assert (source.width, source.height, source.fps) == (1280, 720, 30)
    assert calls == [
        ("open", 1, 700),
        ("set", 10, 1280),
        ("set", 11, 720),
        ("set", 12, 30.0),
        ("set", 13, "MJPG"),
    ]


def test_background_writer_never_blocks_the_camera(tmp_path):
    from gaitedge.recorder import BackgroundWriter, ClipWriter

    writer = BackgroundWriter(ClipWriter(tmp_path / "c.mkv", 320, 180, fps=60), max_queue=4)
    start = time.perf_counter()
    for i, frame in enumerate(_frames(200)):
        writer.write(frame, i / 60)
    assert time.perf_counter() - start < 1.0   # put_nowait, never waits
    writer.close()
    assert writer.writer.frames + writer.dropped == 200


# --------------------------------------------------------------------------
# queue
# --------------------------------------------------------------------------
def test_jobs_move_through_states(tmp_path):
    from gaitedge.spool import Spool

    spool = Spool(tmp_path)
    job = spool.new_job("dev")
    assert job.state == "recording"
    spool.move(job, "pending", "recorded")
    assert spool.counts()["pending"] == 1
    assert spool.next("pending").id == job.id
    data = json.loads((job.dir / "job.json").read_text())
    assert [h["event"] for h in data["history"]] == ["recording started", "recorded"]


def test_recovery_after_a_power_cut(tmp_path):
    from gaitedge.recorder import ClipWriter
    from gaitedge.spool import Spool

    spool = Spool(tmp_path)
    interrupted = spool.new_job("dev")
    writer = ClipWriter(interrupted.clip, 320, 180, fps=60)
    for i, frame in enumerate(_frames(360)):
        writer.write(frame, i / 60)
    writer.close()
    stub = spool.new_job("dev")              # cut off before a usable clip
    processing = spool.new_job("dev")
    spool.move(processing, "processing")

    spool.recover(min_clip_s=4.0)

    assert {j.id for j in spool.jobs("pending")} == {interrupted.id, processing.id}
    assert [j.id for j in spool.jobs("failed")] == [stub.id]


def test_undelivered_work_is_never_pruned(tmp_path):
    from gaitedge.spool import Spool

    spool = Spool(tmp_path)
    waiting = spool.new_job("dev")
    (waiting.dir / "clip.mkv").write_bytes(b"x" * 2_000_000)
    spool.move(waiting, "upload")
    finished = spool.new_job("dev")
    (finished.dir / "clip.mkv").write_bytes(b"x" * 2_000_000)
    spool.move(finished, "done")

    spool.prune(max_gb=0.000001, keep_days=30)

    assert spool.counts()["upload"] == 1
    assert spool.counts()["done"] == 0
    assert spool.full(max_gb=0.000001)


def _created_days_ago(job, days):
    """Rewrite a job's created_at to ``days`` ago (same format as new_job)."""
    import datetime

    dt = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days)
    job.data["created_at"] = dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    job.save()


def test_prune_keeps_result_json_for_old_finished_jobs(tmp_path):
    from gaitedge.spool import Spool

    spool = Spool(tmp_path)
    job = spool.new_job("dev")
    (job.dir / "clip.mkv").write_bytes(b"x" * 2_000_000)
    (job.dir / "overlay.mp4").write_bytes(b"y" * 500_000)
    (job.dir / "result.json").write_text('{"metrics": {"gait_speed_mps": 1.1}}')
    faces = job.dir / "faces"
    faces.mkdir()
    (faces / "face_0.jpg").write_bytes(b"z" * 4_000)
    spool.move(job, "done")
    _created_days_ago(job, 30)

    removed = spool.prune(max_gb=20.0, keep_days=14)

    assert removed == []
    assert not (job.dir / "clip.mkv").exists()
    assert not (job.dir / "overlay.mp4").exists()
    assert not (job.dir / "faces").exists()
    assert (job.dir / "result.json").read_text().startswith('{"metrics"')
    assert (job.dir / "job.json").exists()
    assert spool.counts()["done"] == 1
    assert job.id in {j.id for j in spool.jobs("done")}
    kept = [j for j in spool.jobs("done") if j.id == job.id][0]
    assert kept.data["media_pruned"] is True


def test_prune_never_touches_old_undelivered_work(tmp_path):
    import os

    from gaitedge.spool import Spool

    spool = Spool(tmp_path)
    waiting = spool.new_job("dev")
    (waiting.dir / "clip.mkv").write_bytes(b"x" * 2_000_000)
    spool.move(waiting, "upload")
    old = time.time() - 30 * 86400
    os.utime(waiting.dir, (old, old))

    spool.prune(max_gb=20.0, keep_days=14)

    assert spool.counts()["upload"] == 1
    assert (waiting.dir / "clip.mkv").exists()


def test_prune_under_disk_pressure_strips_media_not_results(tmp_path):
    from gaitedge.spool import Spool

    spool = Spool(tmp_path)
    finished = spool.new_job("dev")
    (finished.dir / "clip.mkv").write_bytes(b"x" * 2_000_000)
    (finished.dir / "result.json").write_text('{"metrics": {"gait_speed_mps": 1.1}}')
    spool.move(finished, "done")

    spool.prune(max_gb=0.000001, keep_days=30)

    assert not (finished.dir / "clip.mkv").exists()
    assert (finished.dir / "result.json").exists()
    assert spool.counts()["done"] == 1


def test_prune_deletes_old_job_with_no_result_whole(tmp_path):
    from gaitedge.spool import Spool

    spool = Spool(tmp_path)
    job = spool.new_job("dev")
    (job.dir / "clip.mkv").write_bytes(b"x" * 2_000_000)
    spool.move(job, "done")
    _created_days_ago(job, 30)

    removed = spool.prune(max_gb=20.0, keep_days=14)

    assert removed == [job.id]
    assert not job.dir.exists()
    assert spool.counts()["done"] == 0


def test_prune_age_comes_from_created_at_not_folder_mtime(tmp_path):
    import os

    from gaitedge.spool import Spool

    spool = Spool(tmp_path)
    # Old by created_at, but the folder itself was just touched (as a strip
    # or a faces/ view would do): prune must still treat it as old.
    old_job = spool.new_job("dev")
    (old_job.dir / "clip.mkv").write_bytes(b"x" * 2_000_000)
    (old_job.dir / "result.json").write_text('{"metrics": {}}')
    spool.move(old_job, "done")
    _created_days_ago(old_job, 30)
    now = time.time()
    os.utime(old_job.dir, (now, now))

    spool.prune(max_gb=20.0, keep_days=14)

    assert not (old_job.dir / "clip.mkv").exists()
    assert (old_job.dir / "result.json").exists()

    # Fresh by created_at, but the folder mtime is old: prune must leave it.
    fresh_job = spool.new_job("dev")
    (fresh_job.dir / "clip.mkv").write_bytes(b"x" * 2_000_000)
    (fresh_job.dir / "result.json").write_text('{"metrics": {}}')
    spool.move(fresh_job, "done")
    old = time.time() - 30 * 86400
    os.utime(fresh_job.dir, (old, old))

    spool.prune(max_gb=20.0, keep_days=14)

    assert (fresh_job.dir / "clip.mkv").exists()
    assert (fresh_job.dir / "result.json").exists()


def test_prune_skips_already_stripped_jobs(tmp_path):
    from gaitedge.spool import Spool

    spool = Spool(tmp_path)
    job = spool.new_job("dev")
    (job.dir / "clip.mkv").write_bytes(b"x" * 2_000_000)
    (job.dir / "result.json").write_text('{"metrics": {}}')
    spool.move(job, "done")
    _created_days_ago(job, 30)

    spool.prune(max_gb=20.0, keep_days=14)
    kept = [j for j in spool.jobs("done") if j.id == job.id][0]
    assert kept.data["media_pruned"] is True

    # A second prune must not re-process the job: result stays, and the
    # job is still listed in done.
    spool.prune(max_gb=20.0, keep_days=14)

    assert (job.dir / "result.json").exists()
    assert spool.counts()["done"] == 1


# --------------------------------------------------------------------------
# trigger
# --------------------------------------------------------------------------
def test_motion_starts_and_stops_a_clip(settings_factory):
    from gaitedge.trigger import MotionTrigger

    settings = settings_factory(trigger__warmup_s=0.5, trigger__pre_roll_s=0.5,
                                trigger__stop_after_s=1.0)
    trigger = MotionTrigger(settings, fps=30)
    background = np.full((180, 320, 3), 90, dtype=np.uint8)
    events = []
    for i in range(30 * 8):
        t = i / 30
        frame = background.copy()
        if 2.0 <= t < 5.0:                     # a "person" crosses the frame
            x = int((t - 2.0) / 3.0 * 280)
            frame[40:170, x:x + 40] = 230
        events.append(trigger.feed(frame, t).kind)

    starts = [i for i, k in enumerate(events) if k == "start"]
    stops = [i for i, k in enumerate(events) if k == "stop"]
    assert len(starts) == 1 and len(stops) == 1
    assert 2.0 <= starts[0] / 30 < 2.6          # within a few frames of entering
    assert 5.5 <= stops[0] / 30 < 6.6           # after stop_after_s of stillness


def test_pre_roll_keeps_the_first_steps(settings_factory):
    from gaitedge.trigger import MotionTrigger

    settings = settings_factory(trigger__warmup_s=0.0, trigger__pre_roll_s=1.0)
    trigger = MotionTrigger(settings, fps=30)
    background = np.full((180, 320, 3), 90, dtype=np.uint8)
    for i in range(60):
        event = trigger.feed(background, i / 30)
    frame = background.copy()
    for i in range(60, 70):
        frame = background.copy()
        frame[40:170, (i - 60) * 10:(i - 60) * 10 + 40] = 230
        event = trigger.feed(frame, i / 30)
        if event.kind == "start":
            break
    assert event.kind == "start"
    assert len(event.frames) == 30               # a full second of pre-roll


def test_motion_region_ignores_movement_outside_the_hallway(settings_factory):
    from gaitedge.trigger import MotionTrigger

    settings = settings_factory(trigger__warmup_s=0.0, trigger__pre_roll_s=0.5,
                                trigger__stop_after_s=1.0)
    # Right half of the picture is the hallway; the left half is a door/TV.
    region = [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]
    trigger = MotionTrigger(settings, fps=30, region_points=region)
    background = np.full((180, 320, 3), 90, dtype=np.uint8)
    for i in range(60):
        assert trigger.feed(background, i / 30).kind == "idle"

    events = []
    for i in range(60, 120):
        frame = background.copy()
        x = (i - 60) % 100
        frame[20:170, x:x + 40] = 230          # movement only outside region
        events.append(trigger.feed(frame, i / 30).kind)
    assert "start" not in events
    assert trigger.last_moving_frac == pytest.approx(0.0, abs=0.01)

    events = []
    for i in range(120, 180):
        frame = background.copy()
        x = 180 + (i - 120) % 100
        frame[20:170, x:x + 40] = 230          # movement inside region
        events.append(trigger.feed(frame, i / 30).kind)
    assert "start" in events


def test_motion_region_validation_and_round_trip(tmp_path, settings_factory):
    from gaitedge import geometry

    region = geometry.MotionRegion.from_points(
        [(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)])
    assert region.area_frac == pytest.approx(0.64)
    settings = settings_factory()
    region.save(geometry.motion_region_path(settings))
    loaded = geometry.load_motion_region(settings)
    assert loaded == region
    assert geometry.describe(settings)["motion_region"].startswith("4 points")

    with pytest.raises(ValueError, match="at least three"):
        geometry.MotionRegion.from_points([(0.1, 0.1), (0.9, 0.9)])
    with pytest.raises(ValueError, match="crosses itself"):
        geometry.MotionRegion.from_points(
            [(0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)])
    with pytest.raises(ValueError, match="between 5% and 95%"):
        geometry.MotionRegion.from_points(
            [(0.45, 0.45), (0.55, 0.45), (0.55, 0.55), (0.45, 0.55)])


# --------------------------------------------------------------------------
# uploads
# --------------------------------------------------------------------------
@pytest.fixture
def receiver(tmp_path):
    from dev_receiver import serve

    def start(fail_first=0, token="devtoken"):
        server = serve(0, tmp_path / "received", token, fail_first)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, f"http://127.0.0.1:{server.server_address[1]}"

    servers = []

    def factory(**kw):
        server, url = start(**kw)
        servers.append(server)
        return url

    yield factory
    for s in servers:
        s.shutdown()


def _ready_job(settings, processed_on="device"):
    from gaitedge.spool import Spool

    spool = Spool(settings.root / "spool")
    job = spool.new_job(settings.device_id, duration_s=12.0, processed_on=processed_on)
    (job.dir / "clip.mkv").write_bytes(b"clip")
    (job.dir / "result.json").write_text(json.dumps({"summary": {"is_walk": True}}))
    (job.dir / "overlay.mp4").write_bytes(b"mp4")
    job.save()
    return spool, spool.move(job, "upload")


def test_upload_delivers_a_walk(settings_factory, receiver, tmp_path):
    from gaitedge.uploader import Uploader

    url = receiver()
    settings = settings_factory(upload__server_url=url, upload__token="devtoken")
    _, job = _ready_job(settings)

    reply = Uploader(settings).send_walk(job)

    stored = tmp_path / "received" / "walks" / reply["walk_id"]
    assert sorted(p.name for p in stored.iterdir()) == ["manifest.json", "overlay.mp4",
                                                       "result.json"]
    manifest = json.loads((stored / "manifest.json").read_text())
    assert manifest["processed_on"] == "device"
    assert manifest["device"]["device_id"] == "test-device"


def test_server_analysis_sends_the_raw_clip(settings_factory, receiver, tmp_path):
    from gaitedge.uploader import Uploader

    settings = settings_factory(upload__server_url=receiver(), upload__token="devtoken")
    _, job = _ready_job(settings, processed_on="server")
    reply = Uploader(settings).send_walk(job)
    stored = tmp_path / "received" / "walks" / reply["walk_id"]
    assert sorted(p.name for p in stored.iterdir()) == ["clip.mkv", "manifest.json"]


def test_a_repeated_upload_is_not_stored_twice(settings_factory, receiver, tmp_path):
    """A device that lost the reply sends again; that must not be a second walk."""
    from gaitedge.uploader import Uploader

    settings = settings_factory(upload__server_url=receiver(), upload__token="devtoken")
    _, job = _ready_job(settings)
    uploader = Uploader(settings)
    first = uploader.send_walk(job)
    second = uploader.send_walk(job)
    assert second.get("duplicate") is True
    assert second["walk_id"] == first["walk_id"]
    assert len(list((tmp_path / "received" / "walks").iterdir())) == 1


def test_an_outage_is_retried_and_a_bad_token_is_not(settings_factory, receiver):
    from gaitedge.uploader import UploadError, Uploader

    settings = settings_factory(upload__server_url=receiver(fail_first=1),
                                upload__token="devtoken")
    _, job = _ready_job(settings)
    with pytest.raises(UploadError) as outage:
        Uploader(settings).send_walk(job)
    assert not outage.value.permanent

    bad = settings_factory(upload__server_url=receiver(), upload__token="wrong")
    _, job = _ready_job(bad)
    with pytest.raises(UploadError) as rejected:
        Uploader(bad).send_walk(job)
    assert rejected.value.permanent


# --------------------------------------------------------------------------
# the service, end to end, on a replayed walk
# --------------------------------------------------------------------------
def test_service_records_and_forwards_a_walk(settings_factory, receiver, tmp_path):
    """Replay a real walk through the service in server-analysis mode.

    Exercises camera -> trigger -> recorder -> queue -> uploader without pose
    estimation, so it runs in seconds.
    """
    from gaitedge.agent import Agent

    url = receiver()
    settings = settings_factory(upload__server_url=url, upload__token="devtoken",
                                processing__mode="remote", trigger__max_clip_s=12.0)
    agent = Agent(settings)
    agent.run(max_clips=1)          # returns once the walk is delivered

    walks = list((tmp_path / "received" / "walks").iterdir())
    assert len(walks) == 1
    clip = walks[0] / "clip.mkv"
    assert clip.stat().st_size > 10_000
    from gaitscreen.io.video import timed_frames
    stamps = [ms for _, _, ms in timed_frames(clip)]
    assert len(stamps) > 60 * 4
    # raw footage leaves the device once delivered
    done_job = agent.spool.jobs("done")[0]
    assert not done_job.clip.exists()


def test_live_view_serves_page_status_and_frames():
    import json
    import urllib.request

    import cv2

    from gaitedge.preview import Preview

    preview = Preview(port=0, fps=100, status=lambda: {"device": "d1", "recording": True})
    base = f"http://127.0.0.1:{preview.port}"
    try:
        page = urllib.request.urlopen(base + "/").read()
        assert b"gaitedge" in page
        # The health tooltip joins issue messages with a JS newline escape;
        # a literal newline inside the JS string breaks the whole page script.
        assert b"join('\\n')" in page
        assert json.loads(urllib.request.urlopen(base + "/status").read())["device"] == "d1"
        frame = np.full((720, 1280, 3), 90, np.uint8)
        preview.offer(frame, recording_s=3.0, motion=0.05)
        snap = urllib.request.urlopen(base + "/snapshot.jpg").read()
        image = cv2.imdecode(np.frombuffer(snap, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape[1] == 960                      # downscaled
        assert image[2, 480, 2] > image[2, 480, 0] + 50   # red recording border

        stream = urllib.request.urlopen(base + "/stream", timeout=5)
        time.sleep(0.05)
        preview.offer(frame)                              # a viewer is now watching
        assert stream.readline().startswith(b"--frame")
        stream.close()
    finally:
        preview.close()


def test_identity_setting_accepts_a_bare_yaml_off(settings_factory):
    # `identity: off` in YAML arrives as False; it must still mean off.
    assert settings_factory(processing__identity=False)["processing.identity"] == "off"
    assert settings_factory()["processing.identity"] == "faces"
    with pytest.raises(ValueError, match="processing.identity"):
        settings_factory(processing__identity="everything")


# -- calibration -----------------------------------------------------------------
FLOOR_MARKS = [[349.6, 478.3], [942.0, 478.2], [859.8, 408.7], [432.0, 408.7]]


def _board_frame(x, y, distance, tilt, w=1280, h=720):
    """A flat checkerboard (9x6 inner corners) as a real distortion-free camera sees it.

    The board is placed in front of a pinhole camera and projected, so every
    picture is one a real camera could take; warping a flat image freely
    would give pictures no lens could, and mislead the calibration.
    """
    import cv2

    tile, mm = 30, 0.025 / 30                  # texture pixels; metres per texture pixel
    board = (np.indices((7, 10)).sum(0) % 2).astype(np.uint8) * 255
    board = np.pad(np.kron(board, np.ones((tile, tile), np.uint8)), tile, constant_values=255)
    bh, bw = board.shape
    fx = 900.0
    matrix = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]])
    rot = cv2.Rodrigues(np.array([tilt, -tilt * 0.8, 0.05]))[0]
    centre = np.linalg.inv(matrix) @ np.array([x * w, y * h, 1.0]) * distance
    to_metres = np.array([[mm, 0, -bw * mm / 2], [0, mm, -bh * mm / 2], [0, 0, 1]])
    homography = matrix @ np.column_stack([rot[:, 0], rot[:, 1], centre]) @ to_metres
    frame = cv2.warpPerspective(board, homography, (w, h), borderValue=180)
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


def test_calibration_choice_prefers_floor_marks_and_reports_it(settings_factory):
    from gaitscreen.calibration.floor import FloorSetup

    from gaitedge import geometry

    s = settings_factory(processing__coverage_m=4.0)
    calibration, lens, report = geometry.for_video(s, 1280, 720)
    assert calibration.method == "two_point" and "coverage" in report["speed_from"]

    FloorSetup.from_pixels(FLOOR_MARKS, 1280, 720, length_m=3, depth_m=1.2).save(
        geometry.floor_path(s))
    calibration, lens, report = geometry.for_video(s, 1280, 720)
    assert calibration.method == "homography" and "floor marks" in report["speed_from"]

    # A recording of another shape: the marks cannot apply, so speed falls back.
    calibration, lens, report = geometry.for_video(s, 640, 480)
    assert calibration.method == "two_point"
    assert any("floor marks not used" in n for n in report["notes"])


def test_calibration_page_saves_checks_and_refuses_bad_marks(settings_factory):
    import urllib.error
    import urllib.request

    from gaitedge import calibrate_page, geometry
    from gaitedge.agent import Agent
    from gaitedge.preview import Preview

    s = settings_factory()
    agent = Agent(s)
    agent.frame_size = (1280, 720)
    get, post = calibrate_page.routes(agent)
    agent._preview = Preview(port=0, get_routes=get, post_routes=post)
    agent._preview.offer(np.full((720, 1280, 3), 120, np.uint8))
    base = f"http://127.0.0.1:{agent._preview.port}"

    def send(path, body):
        request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as reply:
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        assert b"Floor marks" in urllib.request.urlopen(base + "/calibrate").read()
        status, reply = send("/calibrate/floor", {"points": FLOOR_MARKS[::-1], "length_m": 3,
                                                  "depth_m": 1.2})
        assert status == 400 and not geometry.floor_path(s).exists()
        status, reply = send("/calibrate/floor", {"points": FLOOR_MARKS, "length_m": 3,
                                                  "depth_m": 1.2, "diagonal_m": 3.23,
                                                  "test_walk_confirmed": True})
        assert status == 200 and reply["ok"], reply
        assert geometry.floor_path(s).exists()
        check = urllib.request.urlopen(base + "/calibrate/check.jpg").read()
        assert check[:2] == b"\xff\xd8"
        state = json.loads(urllib.request.urlopen(base + "/calibrate/state").read())
        assert state["floor"]["length_m"] == 3 and state["lens"] is None
    finally:
        agent._preview.close()


def test_lens_session_collects_boards_and_saves_a_lens(settings_factory):
    from gaitedge import calibrate_page, geometry
    from gaitedge.agent import Agent

    s = settings_factory()
    agent = Agent(s)
    agent.frame_size = (1280, 720)
    _, post = calibrate_page.routes(agent)
    assert post["/calibrate/lens/start"]({})[0] == 200
    session = agent.lens_session
    rng = np.random.default_rng(1)
    for x in np.linspace(0.18, 0.82, 5):
        for y in np.linspace(0.25, 0.75, 4):
            session.offer(_board_frame(x, y, rng.uniform(0.45, 0.7), rng.uniform(-0.5, 0.5)))
            for _ in range(100):                     # wait for the detector
                time.sleep(0.02)
                if session._queue.empty():
                    break
            time.sleep(0.05)
    status = session.status()
    assert status["ready"], status
    code, _, body = post["/calibrate/lens/finish"]({})
    reply = json.loads(body)
    assert code == 200 and reply["ok"], reply
    assert agent.lens_session is None, "recording resumes"
    lens = geometry.load_lens(s)
    assert lens.error_px < 1.0
    # A distortion-free picture: the fitted lens should barely move points.
    shift = lens.undistort_px([[200, 150], [1100, 600]], 1280, 720) - [[200, 150], [1100, 600]]
    assert np.abs(shift).max() < 3.0


def test_changes_are_only_taken_from_the_device_itself():
    from gaitedge.preview import _is_local

    assert _is_local("127.0.0.1") and _is_local("::1")
    assert not _is_local("192.168.1.20")


def test_command_line_loads_and_writes_a_board(tmp_path, settings_factory):
    """Imports every command (a syntax slip in one breaks them all) and runs two."""
    import cv2

    from gaitedge import cli

    s = settings_factory()
    config = s.source
    assert cli.main(["--config", str(config), "checkerboard",
                     "--out", str(tmp_path / "b.png")]) == 0
    board = cv2.imread(str(tmp_path / "b.png"))
    from gaitscreen.calibration.lens import find_board
    assert find_board(cv2.resize(board, None, fx=0.25, fy=0.25), (9, 6)) is not None
    assert cli.main(["--config", str(config), "status"]) == 0


def test_walks_page_lists_queue_shows_results_and_guards_replay(settings_factory):
    import urllib.error
    import urllib.request

    from gaitedge import walks_page
    from gaitedge.agent import Agent
    from gaitedge.preview import Preview

    s = settings_factory()
    agent = Agent(s)
    done = agent.spool.new_job("test-device", duration_s=20.0)
    done.data.update(analysis_s=40.0, summary={"is_walk": True, "headline": "Typical walk",
                                               "tone": "good", "quality_score": 0.9,
                                               "strides_valid": 12})
    done.save()
    (done.dir / "result.json").write_text(json.dumps({
        "summary": done.data["summary"], "metrics": {"gait_speed_mps": 1.1, "cadence_spm": 104},
        "cards": [{"name": "Walking speed", "status": "good", "value": "1.10 m/s"}],
        "identity": {"faces": [{"embedding": [0.1] * 128, "score": 0.9, "size_px": 80, "t": 1.0}]},
        "events": [{"t": 1.0, "kind": "heel_strike", "side": "left"}]}))
    (done.dir / "overlay.mp4").write_bytes(bytes(range(256)) * 4)
    agent.spool.move(done, "done", "analysed on device")
    waiting = agent.spool.new_job("test-device", duration_s=30.0)
    agent.spool.move(waiting, "pending", "recorded")
    agent.discarded.append({"id": "x", "headline": "No walk", "duration_s": 5.0})

    get, prefix = walks_page.routes(agent)
    preview = Preview(port=0, get_routes=get, prefix_routes=prefix)
    base = f"http://127.0.0.1:{preview.port}"
    try:
        page = urllib.request.urlopen(base + "/walks").read()
        assert b"Walks" in page
        assert b"longer than usual" in page
        assert b"usually about" in page
        assert b" of ~" not in page
        listing = json.loads(urllib.request.urlopen(base + "/walks/list").read())
        assert listing["counts"]["done"] == 1 and listing["counts"]["pending"] == 1
        assert listing["analysis_ratio"] == 2.0           # 40 s of work for 20 s of video
        assert listing["backlog_s"] == 60                 # the waiting 30 s walk
        row = next(j for j in listing["jobs"] if j["state"] == "done")
        assert row["metrics"]["cadence_spm"] == 104 and row["faces"] == 1
        assert listing["discarded"][0]["headline"] == "No walk"

        detail = json.loads(urllib.request.urlopen(base + f"/walks/job/{done.id}").read())
        assert detail["result"]["cards"][0]["value"] == "1.10 m/s"
        assert "embedding" not in detail["result"]["identity"]["faces"][0]
        assert detail["overlay_url"] and detail["media_allowed"]

        ranged = urllib.request.urlopen(urllib.request.Request(
            base + detail["overlay_url"], headers={"Range": "bytes=10-19"}))
        assert ranged.status == 206 and ranged.read() == bytes(range(10, 20))
        assert ranged.headers["Content-Range"] == "bytes 10-19/1024"

        for bad in ("/walks/job/../../etc", "/walks/job/nope", "/walks/media/x/clip.mkv"):
            with pytest.raises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(base + bad)
            assert err.value.code == 404
    finally:
        preview.close()


def test_analysis_estimate_uses_recent_jobs_and_fixed_overhead():
    from gaitedge.walks_page import _WalksPage

    # 20 s of fixed work plus 2 s per second of video.
    rows = [
        {"state": "done", "duration_s": 30.0, "analysis_s": 80.0},
        {"state": "failed", "duration_s": 20.0, "analysis_s": 60.0},
        {"state": "done", "duration_s": 10.0, "analysis_s": 40.0},
        {"state": "processing", "duration_s": 10.0, "analysis_s": 999.0},
    ]
    assert _WalksPage._analysis_estimate(rows, 40.0) == pytest.approx(100.0)
    assert _WalksPage._analysis_estimate(rows[:1], 15.0) == pytest.approx(40.0)
    assert _WalksPage._analysis_estimate([], 15.0) is None
    assert _WalksPage._analysis_estimate(rows, 0) is None

    # The 21st finished job is old history and must not move the estimate.
    recent = [{"state": "done", "duration_s": 10.0, "analysis_s": 20.0}
              for _ in range(20)]
    recent.append({"state": "done", "duration_s": 10.0, "analysis_s": 1000.0})
    assert _WalksPage._analysis_estimate(recent, 10.0) == pytest.approx(20.0)


def test_walks_listing_marks_overdue_analysis_without_zero_backlog(settings_factory):
    import time as _time

    from gaitedge import walks_page
    from gaitedge.agent import Agent

    agent = Agent(settings_factory())
    done = agent.spool.new_job("test-device", duration_s=13.0)
    done.data.update(analysis_s=27.0)
    done.save()
    agent.spool.move(done, "done", "analysed on device")

    current = agent.spool.new_job("test-device", duration_s=13.0)
    agent.spool.move(current, "processing", "analysis started")
    started = _time.strftime("%Y-%m-%dT%H:%M:%S%z",
                             _time.localtime(_time.time() - 43))
    current.data["history"][-1]["at"] = started
    current.save()

    listing = json.loads(walks_page._WalksPage(agent).listing()[2])
    row = next(j for j in listing["jobs"] if j["state"] == "processing")
    assert row["expected_s"] == 27
    assert row["elapsed_s"] >= 43
    # Overdue does not mean finished: keep a small remaining allowance.
    assert listing["backlog_s"] == 7


def test_processor_never_calls_no_coherent_person_a_walk():
    from types import SimpleNamespace

    from gaitedge.processor import result_to_dict
    from gaitscreen.config import Config
    from gaitscreen.types import QualityReport, SessionMetrics

    result = SimpleNamespace(
        analysis=SimpleNamespace(
            cycle_summary={"n_valid": 4}, view=None, passes=[object()],
            events=[]),
        extraction=SimpleNamespace(info=SimpleNamespace(
            path="clip.mkv", width=1280, height=720, fps=30.0,
            duration_s=13.0, dropped_frames=0, drop_rate_pct=0.0)),
        metrics=SessionMetrics(cadence_spm=145.0),
        quality=QualityReport(score=0.68, low_confidence=False),
        flags=SimpleNamespace(flags=[]),
        diagnostics=SimpleNamespace(
            no_coherent_person=True, diagnostics=[]),
        all_notes=[],
    )

    payload = result_to_dict(result, Config.load())

    assert payload["summary"]["is_walk"] is False
    assert payload["summary"]["no_coherent_person"] is True
    assert payload["summary"]["tone"] == "insufficient"


def test_manual_trigger_never_records_by_itself(settings_factory):
    from gaitedge.trigger import ManualTrigger, make_trigger

    trigger = make_trigger(settings_factory(trigger__mode="manual"), 60.0)
    assert isinstance(trigger, ManualTrigger)
    frame = np.full((360, 640, 3), 0, np.uint8)
    for i in range(600):   # ten seconds of a scene that changes every frame
        frame[:] = (i * 37) % 255
        assert trigger.feed(frame, i / 60).kind == "idle"
    assert trigger.flush() is None


def test_recording_status_says_whether_and_why_not(settings_factory):
    import time as _time

    from gaitedge.agent import Agent

    agent = Agent(settings_factory(trigger__mode="manual"))
    assert agent.recording_status()["now"] == "camera off"
    agent._camera_running = True
    status = agent.recording_status()
    assert status["now"] == "off" and status["enabled"] is False and status["mode"] == "manual"

    agent = Agent(settings_factory())
    agent._camera_running = True
    assert agent.recording_status()["now"] == "watching"
    agent._paused_for_disk = True
    assert agent.recording_status()["now"] == "paused"
    agent._clip_started = _time.monotonic() - 3
    status = agent.recording_status()
    assert status["now"] == "recording" and status["recording_s"] >= 3
    assert "recording_status" in agent._live_status()


def test_people_page_groups_walks_by_face_and_keeps_faces_local(settings_factory):
    import urllib.request
    from types import SimpleNamespace

    from gaitedge import people_page
    from gaitedge.agent import Agent
    from gaitedge.preview import Preview

    rng = np.random.default_rng(1)
    people = [rng.normal(size=128) for _ in range(2)]

    def faces_of(person, n=4):
        out = []
        for _ in range(n):
            v = people[person] + rng.normal(scale=0.35, size=128)
            out.append({"embedding": (v / np.linalg.norm(v)).round(5).tolist(),
                        "score": 0.9, "size_px": 60, "t": 1.0})
        return out

    agent = Agent(settings_factory())
    plan = [0, 0, 1, 0, 1, None]       # who walked; None = no face found
    for who in plan:
        job = agent.spool.new_job("test-device", duration_s=20.0)
        (job.dir / "result.json").write_text(json.dumps({
            "summary": {"is_walk": True, "headline": "walk", "tone": "good"},
            "metrics": {"gait_speed_mps": 1.0},
            "identity": {"faces": faces_of(who) if who is not None else []}}))
        agent.spool.move(job, "done", "analysed on device")
    broken = agent.spool.new_job("test-device")
    (broken.dir / "result.json").write_text("")          # cut short by a power cut
    agent.spool.move(broken, "done", "analysed on device")

    get, prefix = people_page.routes(agent)
    preview = Preview(port=0, get_routes=get, prefix_routes=prefix)
    base = f"http://127.0.0.1:{preview.port}"
    try:
        html = urllib.request.urlopen(base + "/people").read()
        assert b"People" in html
        # Cover tries later stored faces when the first picture cannot be made.
        assert b"faceFallback" in html and b"cover.faces.length" in html
        data = json.loads(urllib.request.urlopen(base + "/people/api/groups?strict=0.5").read())
        assert data["walks_total"] == 6 and data["walks_with_faces"] == 5
        assert sorted(g["size"] for g in data["groups"]) == [2, 3]
        assert len(data["without_faces"]) == 1
        assert "embeddings" not in data["groups"][0]["walks"][0]
        # Out-of-range strictness is clamped, not an error.
        assert json.loads(urllib.request.urlopen(
            base + "/people/api/groups?strict=9").read())["strict"] == people_page.MAX_STRICT
    finally:
        preview.close()

    page = prefix["/people/api/"].__self__
    remote = SimpleNamespace(rest="groups", query={}, headers={}, local=False)
    assert page.api(remote)[0] == 403
    remote.rest = "x/0.jpg"
    assert page.face(remote)[0] == 403


def test_people_pictures_are_made_ahead_once(settings_factory):
    from gaitedge import people_page
    from gaitedge.agent import Agent

    agent = Agent(settings_factory())
    for _ in range(2):
        job = agent.spool.new_job("test-device", duration_s=20.0)
        v = np.ones(128) / np.sqrt(128)
        (job.dir / "result.json").write_text(json.dumps({"summary": {}, "identity": {
            "faces": [{"embedding": v.tolist(), "score": 0.9, "size_px": 60, "t": 1.0}]}}))
        agent.spool.move(job, "done", "analysed on device")
    page = people_page.routes(agent)[1]["/people/face/"].__self__
    todo = page._missing_main_pictures()
    assert len(todo) == 2 and todo[0].name > todo[1].name        # newest first
    # No clip to cut from: marked not found, so it is never tried again.
    assert page._ensure_thumb(todo[0], 0) is None
    assert (todo[0] / "faces" / "face_0.none").exists()
    assert page._missing_main_pictures() == [todo[1]]


def test_people_face_box_thumbnail_crops_without_second_match(tmp_path):
    import cv2

    from gaitedge import people_page

    video = tmp_path / "overlay.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    assert writer.isOpened()
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[40:100, 120:170] = (0, 0, 255)
    for _ in range(10):
        writer.write(frame)
    writer.release()

    thumb = people_page.face_box_thumbnail(video, 0.0, [120 / 320, 40 / 240, 50 / 320, 60 / 240])
    assert thumb is not None and thumb[:2] == b"\xff\xd8"
    assert people_page.face_box_thumbnail(video, 0.0, [2, 0, 0.1, 0.1]) is None


def test_calibrate_page_saves_motion_region_and_resets_trigger(settings_factory):
    from gaitedge import calibrate_page, geometry

    settings = settings_factory()

    class FakeAgent:
        def __init__(self):
            self.settings = settings
            self.frame_size = (1280, 720)
            self.lens_session = None
            self.lens_result = None
            self.resets = 0

        def reset_trigger(self):
            self.resets += 1

    agent = FakeAgent()
    get_routes, post_routes = calibrate_page.routes(agent)
    assert "/calibrate/motion-region" in post_routes
    status, _, body = post_routes["/calibrate/motion-region"]({
        "points": [[0.2, 0.05], [0.95, 0.05], [0.95, 0.95], [0.2, 0.95]],
    })
    payload = json.loads(body)
    assert status == 200 and payload["ok"]
    assert agent.resets == 1
    assert geometry.load_motion_region(settings).area_frac == pytest.approx(0.675)

    status, _, body = get_routes["/calibrate/state"]()
    state = json.loads(body)
    assert status == 200
    assert state["motion_region"]["points"][0] == [0.2, 0.05]

    status, _, body = post_routes["/calibrate/motion-region/delete"]({})
    assert status == 200 and json.loads(body)["ok"]
    assert agent.resets == 2
    assert geometry.load_motion_region(settings) is None


def test_whole_frame_lighting_jump_does_not_start_a_clip(settings_factory):
    from gaitedge.trigger import MotionTrigger

    settings = settings_factory(trigger__warmup_s=0.5, trigger__pre_roll_s=0.5,
                                trigger__stop_after_s=1.0)
    region = [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]
    trigger = MotionTrigger(settings, fps=30, region_points=region)
    dark = np.full((180, 320, 3), 60, dtype=np.uint8)
    bright = np.full((180, 320, 3), 190, dtype=np.uint8)
    for i in range(60):
        assert trigger.feed(dark, i / 30).kind == "idle"

    events = [trigger.feed(bright, i / 30).kind for i in range(60, 180)]
    assert "start" not in events
    assert trigger.lighting_resets >= 1
    assert trigger.last_outside_moving_frac is not None

    # After the relearn warmup, a person inside the region still starts.
    events = []
    for i in range(180, 240):
        frame = bright.copy()
        x = 180 + (i - 180) % 100
        frame[20:170, x:x + 40] = 40
        events.append(trigger.feed(frame, i / 30).kind)
    assert "start" in events


def test_motion_region_sensor_mode_mismatch_is_not_used(settings_factory):
    from gaitedge import geometry
    from gaitedge.agent import Agent

    settings = settings_factory(camera__backend="picamera2",
                                camera__sensor_mode="full",
                                camera__width=1280, camera__height=720)
    region = geometry.MotionRegion.from_points(
        [(0.2, 0.05), (0.95, 0.05), (0.95, 0.95), (0.2, 0.95)],
        camera_backend="picamera2", sensor_mode="auto",
        width=1280, height=720)
    region.save(geometry.motion_region_path(settings))

    loaded = geometry.load_motion_region(settings)
    assert loaded.sensor_mode == "auto"
    warning = loaded.view_warning(settings)
    assert warning is not None and "sensor_mode auto" in warning
    assert "not used" in geometry.describe(settings)["motion_region"]

    trigger = Agent(settings)._make_trigger()
    assert trigger.region_points == ()


def test_motion_region_rotate_uses_effective_picture_size(settings_factory):
    from gaitedge import geometry

    # Camera delivers 1280x720, rotate 90 makes the recorded picture 720x1280.
    # The region was clicked on that rotated picture, so it must not warn.
    settings = settings_factory(camera__backend="picamera2",
                                camera__sensor_mode="auto",
                                camera__rotate=90,
                                camera__width=1280, camera__height=720)
    region = geometry.MotionRegion.from_points(
        [(0.2, 0.05), (0.95, 0.05), (0.95, 0.95), (0.2, 0.95)],
        camera_backend="picamera2", sensor_mode="auto", rotate=90,
        width=720, height=1280)
    assert region.view_warning(settings) is None

    # Same effective shape but upside down: the polygon is in the wrong place.
    flipped = settings_factory(camera__backend="picamera2",
                               camera__sensor_mode="auto",
                               camera__rotate=270,
                               camera__width=1280, camera__height=720)
    warning = region.view_warning(flipped)
    assert warning is not None and "rotate 90" in warning


def test_close_person_heavy_everywhere_without_brightness_jump_still_starts(
        settings_factory, caplog):
    from gaitedge.trigger import MotionTrigger

    settings = settings_factory(trigger__warmup_s=0.5, trigger__pre_roll_s=0.5,
                                trigger__stop_after_s=1.0)
    region = [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]
    trigger = MotionTrigger(settings, fps=30, region_points=region)
    # Checkerboard background and inverted checkerboard "person" have the
    # same mean brightness, so heavy change everywhere has no lighting jump.
    yy, xx = np.mgrid[0:180, 0:320]
    background = np.where((xx // 10 + yy // 10) % 2, 140, 40).astype(np.uint8)
    background = np.repeat(background[:, :, None], 3, axis=2)
    close_person = 180 - background
    for i in range(60):
        assert trigger.feed(background, i / 30).kind == "idle"

    with caplog.at_level("WARNING", logger="gaitedge"):
        events = [trigger.feed(close_person, i / 30).kind
                  for i in range(60, 90)]
    assert "start" in events
    assert trigger.lighting_resets == 0
    assert trigger.possible_camera_bumps >= 1
    assert "possible camera bump" in caplog.text


def test_lighting_jump_without_region_resets_instead_of_starting(
        settings_factory):
    from gaitedge.trigger import MotionTrigger

    settings = settings_factory(trigger__warmup_s=0.5, trigger__pre_roll_s=0.5,
                                trigger__stop_after_s=1.0)
    trigger = MotionTrigger(settings, fps=30)
    dark = np.full((180, 320, 3), 60, dtype=np.uint8)
    bright = np.full((180, 320, 3), 190, dtype=np.uint8)
    for i in range(60):
        assert trigger.feed(dark, i / 30).kind == "idle"
    events = [trigger.feed(bright, i / 30).kind for i in range(60, 120)]
    assert "start" not in events
    assert trigger.lighting_resets >= 1


@pytest.mark.parametrize("fps,ramp_frames", [(30, 8), (60, 20), (60, 90), (60, 150)])
def test_gradual_lighting_ramp_does_not_start_a_clip(
        settings_factory, fps, ramp_frames):
    from gaitedge.trigger import MotionTrigger

    settings = settings_factory(trigger__warmup_s=0.5, trigger__pre_roll_s=0.5,
                                trigger__stop_after_s=1.0)
    region = [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]
    trigger = MotionTrigger(settings, fps=fps, region_points=region)
    for i in range(fps * 2):
        frame = np.full((180, 320, 3), 60, dtype=np.uint8)
        assert trigger.feed(frame, i / fps).kind == "idle"

    events = []
    start = fps * 2
    for j in range(ramp_frames):
        level = round(60 + (190 - 60) * (j + 1) / ramp_frames)
        frame = np.full((180, 320, 3), level, dtype=np.uint8)
        events.append(trigger.feed(frame, (start + j) / fps).kind)
    for j in range(fps * 2):
        frame = np.full((180, 320, 3), 190, dtype=np.uint8)
        events.append(trigger.feed(frame, (start + ramp_frames + j) / fps).kind)
    assert "start" not in events
    assert trigger.lighting_resets >= 1


def test_dark_close_person_uneven_brightness_shift_still_starts(
        settings_factory):
    from gaitedge.trigger import MotionTrigger

    settings = settings_factory(trigger__warmup_s=0.5, trigger__pre_roll_s=0.5,
                                trigger__stop_after_s=1.0)
    region = [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)]
    trigger = MotionTrigger(settings, fps=30, region_points=region)
    background = np.full((180, 320, 3), 140, dtype=np.uint8)
    for i in range(60):
        assert trigger.feed(background, i / 30).kind == "idle"

    # Dark clothing fills the region and part of the outside: heavy change
    # both sides and a large mean shift, but the sides shift unevenly.
    frame = background.copy()
    frame[:, 96:] = 40
    events = [trigger.feed(frame, i / 30).kind for i in range(60, 90)]
    assert "start" in events
    assert trigger.lighting_resets == 0


def test_local_lighting_mainly_inside_region_does_not_start(settings_factory):
    from gaitedge.trigger import MotionTrigger

    settings = settings_factory(trigger__warmup_s=0.5, trigger__pre_roll_s=0.5,
                                trigger__stop_after_s=1.0)
    region = [(0.0, 0.0), (0.65, 0.0), (0.65, 1.0), (0.0, 1.0)]
    trigger = MotionTrigger(settings, fps=30, region_points=region)
    dark = np.full((180, 320, 3), 25, dtype=np.uint8)
    for i in range(90):
        assert trigger.feed(dark, i / 30).kind == "idle"

    # The hallway side brightens a lot; the outside wall barely changes, so
    # outside motion never reaches the heavy-change threshold. Every tile
    # still shifts in the same direction, which is the lighting signature.
    bright = dark.copy()
    bright[:, :208] = 110
    bright[:, 208:] = 32
    events = [trigger.feed(bright, i / 30).kind for i in range(90, 180)]
    assert "start" not in events
    assert trigger.lighting_resets >= 1


def test_slow_local_light_fade_does_not_start(settings_factory):
    from gaitedge.trigger import MotionTrigger

    settings = settings_factory(trigger__warmup_s=0.5, trigger__pre_roll_s=1.5,
                                trigger__stop_after_s=1.0)
    region = [(0.0, 0.0), (0.65, 0.0), (0.65, 1.0), (0.0, 1.0)]
    trigger = MotionTrigger(settings, fps=30, region_points=region)
    bright = np.full((180, 320, 3), 30, dtype=np.uint8)
    bright[:, :208] = 120
    for i in range(90):
        assert trigger.feed(bright, i / 30).kind == "idle"

    # The hallway fades over about 1.5 s while the outside wall barely
    # changes. Broad motion appears before the full brightness signature,
    # so the start decision has to wait for the signature to form.
    events = []
    for step in range(1, 91):
        frame = bright.copy()
        fade = min(step, 45) / 45
        frame[:, :208] = int(120 - 90 * fade)
        frame[:, 208:] = int(30 - 5 * fade)
        events.append(trigger.feed(frame, (90 + step) / 30).kind)
    assert "start" not in events
    assert trigger.lighting_resets >= 1


def test_health_status_reports_no_motion_disk_and_camera(settings_factory, monkeypatch):
    import time as _time

    from gaitedge import health as health_mod
    from gaitedge.agent import Agent

    monkeypatch.setattr(health_mod, "clock_synchronized", lambda: False)
    agent = Agent(settings_factory(health__no_motion_alert_s=3600,
                                   health__disk_free_min_gb=999999))
    agent._camera_running = True
    agent._last_frame_mono = _time.monotonic() - 30
    agent._health_state["last_motion_at"] = _time.time() - 7200
    health = agent.health_status()
    codes = {i["code"] for i in health["issues"]}
    assert health["status"] == "error"
    assert {"camera_stale", "disk_low", "clock_not_synchronized", "no_motion"} <= codes
    assert health["camera"]["frame_age_s"] >= 30
    assert agent._heartbeat()["health"]["status"] == "error"
    assert agent._live_status()["health"]["status"] == "error"


def test_health_state_persists_last_motion(settings_factory):
    import time as _time

    from gaitedge.agent import Agent

    settings = settings_factory()
    agent = Agent(settings)
    agent._health_state["last_motion_at"] = _time.time() - 60
    agent._write_health_state(force=True)
    again = Agent(settings)
    assert again._health_state["last_motion_at"] == agent._health_state["last_motion_at"]


def test_analysis_timeout_is_bounded(settings_factory, monkeypatch):
    import subprocess
    import time as _time
    from types import SimpleNamespace

    from gaitedge.agent import Agent

    agent = Agent(settings_factory(health__analysis_timeout_s=0.2))
    job = SimpleNamespace(dir=agent.settings.root, clip=agent.settings.root / "clip.mkv",
                          id="timeout-job")
    real_popen = subprocess.Popen
    monkeypatch.setattr(
        "gaitedge.agent.subprocess.Popen",
        lambda *a, **k: real_popen(
            ["python3", "-c", "import time; time.sleep(30)"],
            stdout=k.get("stdout"), stderr=k.get("stderr")))
    started = _time.monotonic()
    assert agent._analyse_in_child(job) is False
    assert _time.monotonic() - started < 5


def test_health_ping_adapter_sends_minimal_status_without_token(settings_factory, monkeypatch):
    from types import SimpleNamespace

    from gaitedge.agent import Agent

    calls = []

    def fake_post(url, data=None, headers=None, timeout=None):
        calls.append((url, data.decode(), headers, timeout))
        return SimpleNamespace(ok=True)

    monkeypatch.setattr("requests.post", fake_post)
    agent = Agent(settings_factory(
        health__ping_url="https://hc-ping.com/test-uuid",
        upload__token="secret-token"))
    assert agent._ping_health({"status": "ok", "issues": []}) is True
    assert agent._ping_health(
        {"status": "warning", "issues": [{"code": "no_motion"}]}) is True
    assert agent._ping_health(
        {"status": "error", "issues": [{"code": "camera_stale"}]}) is True
    assert [c[0] for c in calls] == [
        "https://hc-ping.com/test-uuid",
        "https://hc-ping.com/test-uuid",
        "https://hc-ping.com/test-uuid/fail",
    ]
    assert all("secret-token" not in c[1] for c in calls)
    assert all("Authorization" not in c[2] for c in calls)
    assert "status=warning" in calls[1][1] and "no_motion" in calls[1][1]


def test_health_dead_camera_never_frames_is_error(settings_factory):
    import time as _time

    from gaitedge.agent import Agent

    agent = Agent(settings_factory())
    agent._camera_running = True
    agent._camera_opened_mono = _time.monotonic() - 600
    agent._last_frame_mono = None
    health = agent.health_status()
    assert health["status"] == "error"
    assert "camera_stale" in {i["code"] for i in health["issues"]}


def test_health_restart_loop_and_camera_off_after_grace_are_errors(settings_factory):
    import time as _time

    from gaitedge.agent import Agent

    settings = settings_factory()
    agent = Agent(settings)
    agent._health_state["recent_starts"] = [_time.time() - 60, _time.time() - 30,
                                           _time.time()]
    agent._camera_running = False
    agent._started_mono = _time.monotonic() - 120
    health = agent.health_status()
    by_code = {i["code"]: i["severity"] for i in health["issues"]}
    assert by_code["restart_loop"] == "error"
    assert by_code["camera_off"] == "error"


def test_blackout_zeroes_written_clip_but_trigger_sees_original(settings_factory):
    from gaitscreen.calibration.floor import FloorSetup

    from gaitedge import geometry
    from gaitedge.recorder import blackout_outside_polygon
    from gaitedge.trigger import MotionTrigger

    s = settings_factory()
    FloorSetup.from_pixels(FLOOR_MARKS, 1280, 720, length_m=3, depth_m=1.2,
                           diagonal_m=3.23).save(geometry.floor_path(s))
    region = geometry.derived_motion_region(s, 1280, 720)
    assert region is not None and len(region.points) == 6

    frame = np.full((720, 1280, 3), 200, np.uint8)
    written = blackout_outside_polygon(frame, region.points)
    assert np.all(frame == 200)                 # trigger/original untouched
    assert np.all(written[0, 0] == 0)           # outside walking area
    assert np.any(written == 200)               # inside walking area remains

    trigger = MotionTrigger(s, 60, region_points=region.points)
    assert trigger.region_points == region.points


def test_health_warns_when_blackout_enabled_without_region(settings_factory):
    from gaitedge.agent import Agent

    agent = Agent(settings_factory())
    agent._region_points = None
    health = agent.health_status()
    assert "blackout_no_region" in {i["code"] for i in health["issues"]}


def test_view_only_runs_without_opening_camera(settings_factory, monkeypatch):
    import threading
    import time as _time

    import pytest

    from gaitedge import agent as agent_module
    from gaitedge.agent import Agent

    def forbidden_camera(settings):
        raise AssertionError("view-only mode must not open the camera")

    monkeypatch.setattr(agent_module, "open_source", forbidden_camera)
    agent = Agent(settings_factory(preview__enabled=False,
                                   health__no_motion_alert_s=1),
                  view_only=True)
    agent._health_state["last_motion_at"] = _time.time() - 7200
    result = {}
    thread = threading.Thread(
        target=lambda: result.setdefault("code", agent.run()), daemon=True)
    thread.start()
    try:
        deadline = _time.monotonic() + 5
        while agent._status.get("state") != "view-only":
            assert _time.monotonic() < deadline
            _time.sleep(0.01)
        status = agent.recording_status()
        assert status["now"] == "view only"
        assert status["enabled"] is False and status["view_only"] is True
        health = agent.health_status()
        by_code = {i["code"]: i["severity"] for i in health["issues"]}
        assert by_code["view_only"] == "warning"
        assert "camera_off" not in by_code
        assert "blackout_no_region" not in by_code
        assert "no_motion" not in by_code
        assert agent._heartbeat()["view_only"] is True
    finally:
        agent.stop.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert result["code"] == 0

    from gaitedge.cli import build_parser
    args = build_parser().parse_args(["run", "--view-only"])
    assert args.view_only is True and args.max_clips is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "--view-only", "--max-clips", "1"])


def test_view_only_rejects_recording_remote_actions(settings_factory):
    import pytest

    from gaitedge.agent import Agent
    from gaitedge.remote import CommandRunner

    agent = Agent(settings_factory(), view_only=True)
    runner = CommandRunner(agent, cloud=None)
    for action in ("pause_recording", "resume_recording", "restart_service"):
        with pytest.raises(RuntimeError, match="view-only mode"):
            runner._do(action, {})
