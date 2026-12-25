"""Cloud sync, remote actions, and deleting walks -- without the network.

Firestore and Cloudinary are replaced by in-memory fakes with the same
methods CloudSync calls; the REST layer is tested separately against a fake
HTTP session that records requests.
"""
import json
import math
import threading
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pytest


# --------------------------------------------------------------------------
# fakes
# --------------------------------------------------------------------------
class FakeFirestore:
    def __init__(self):
        self.docs: dict[str, dict] = {}
        self.fail_next = 0
        self.project_id = "test-project"

    def _maybe_fail(self):
        from gaitedge.cloud import CloudError

        if self.fail_next:
            self.fail_next -= 1
            raise CloudError("offline")

    def set(self, path, data):
        self._maybe_fail()
        self.docs[path] = dict(data)

    def update(self, path, data):
        self._maybe_fail()
        assert path in self.docs, f"update of missing {path}"
        self.docs[path].update(data)

    def get(self, path):
        self._maybe_fail()
        doc = self.docs.get(path)
        return {**doc, "_id": path.rsplit("/", 1)[-1]} if doc else None

    def delete(self, path):
        self._maybe_fail()
        self.docs.pop(path, None)

    def list(self, collection_path, fields=(), page_size=300):
        self._maybe_fail()
        prefix = collection_path + "/"
        return [{**d, "_id": p[len(prefix):]} for p, d in self.docs.items()
                if p.startswith(prefix) and "/" not in p[len(prefix):]]

    def where_equal(self, parent, collection, field, value, limit=20):
        return [d for d in self.list(f"{parent}/{collection}") if d.get(field) == value][:limit]


class FakeCloudinary:
    def __init__(self):
        self.videos: dict[str, int] = {}

    def upload_video(self, path, public_id):
        self.videos[public_id] = path.stat().st_size
        return {"secure_url": f"https://res.cloudinary.com/demo/video/upload/v1/{public_id}.mp4",
                "public_id": public_id, "bytes": self.videos[public_id], "duration": 9.5}

    def delete_video(self, public_id):
        self.videos.pop(public_id, None)
        return True

    def delete_prefix(self, prefix):
        gone = [k for k in self.videos if k.startswith(prefix)]
        for k in gone:
            del self.videos[k]
        return len(gone)

    def ping(self):
        return True


CLOUD = {"cloud__enabled": True, "cloud__cloudinary__cloud_name": "demo",
         "cloud__cloudinary__api_key": "123", "cloud__cloudinary__api_secret": "shh"}


@pytest.fixture
def cloud_agent(settings_factory, monkeypatch):
    """An Agent whose CloudSync talks to in-memory fakes."""
    from gaitedge import cloud as cloud_module
    from gaitedge.agent import Agent

    firestore, cloudinary = FakeFirestore(), FakeCloudinary()
    real = cloud_module.CloudSync

    def fake_sync(settings, **_):
        return real(settings, firestore=firestore, cloudinary=cloudinary)

    monkeypatch.setattr(cloud_module, "CloudSync", fake_sync)
    agent = Agent(settings_factory(**CLOUD))
    assert agent.cloud is not None, agent._cloud_setup_error
    return agent, firestore, cloudinary


def _analysed_job(agent, state="upload", *, overlay=True, faces=True):
    job = agent.spool.new_job("test-device", duration_s=12.0, trigger="motion")
    (job.dir / "clip.mkv").write_bytes(b"raw clip")
    if overlay:
        (job.dir / "overlay.mp4").write_bytes(b"\x00" * 2048)
    result = {
        "schema": "gaitedge.result/2", "algo_version": "x",
        "summary": {"is_walk": True, "headline": "Steady walk", "tone": "good",
                    "quality_score": 0.9, "strides_valid": 8},
        "metrics": {"gait_speed_mps": 1.1, "cadence_spm": 104.0, "stride_time_cv_pct": float("nan")},
        "cards": [{"name": "Speed", "status": "good", "value": "1.10 m/s"}],
        "flags": [], "recording_feedback": [], "unavailable": {},
        "walk_zone": {"enabled": True, "rectangle_m": [3.0, 1.2]},
        "events": [{"t": 1.0, "kind": "heel_strike", "side": "left"}],
        "identity": {"faces": [{"embedding": [0.1] * 128}], "signature": {"body": {"x": 1}}},
        "processing": {"geometry": {"speed_from": "floor marks"}},
        "overlay": {"file": "overlay.mp4", "browser_playable": True},
        "notes": ["n1"],
    }
    (job.dir / "result.json").write_text(json.dumps(result).replace("NaN", "null"))
    job.data.update(processed_on="device", analysis_s=30.0, summary=result["summary"])
    job.save()
    return agent.spool.move(job, state, "analysed on device")


# --------------------------------------------------------------------------
# Firestore values and Cloudinary signatures
# --------------------------------------------------------------------------
def test_firestore_values_round_trip_and_respect_firestore_limits():
    from gaitedge.cloud import from_value, to_value

    moment = datetime(2026, 12, 17, 9, 3, tzinfo=timezone.utc)
    data = {"n": 3, "f": 1.5, "b": True, "s": "x", "none": None, "nan": math.nan,
            "list": [1, [2, 3]], "map": {"k": [1.0]}, "when": moment}
    value = to_value(data)
    fields = value["mapValue"]["fields"]
    assert fields["n"] == {"integerValue": "3"}           # ints travel as strings
    assert fields["b"] == {"booleanValue": True}           # bool is not an int here
    assert fields["nan"] == {"nullValue": None}            # JSON cannot carry NaN
    assert fields["when"]["timestampValue"].startswith("2026-12-17T09:03:00")
    inner = fields["list"]["arrayValue"]["values"][1]
    assert "mapValue" in inner                             # no array directly in an array
    back = from_value(value)
    assert back["list"] == [1, {"items": [2, 3]}]
    assert back["map"] == {"k": [1.0]} and back["n"] == 3 and back["nan"] is None


def test_cloudinary_signature_matches_the_documented_example():
    from gaitedge.cloud import cloudinary_signature

    # From Cloudinary's "Generating authentication signatures" documentation.
    params = {"eager": "w_400,h_300,c_pad|w_260,h_200,c_crop", "public_id": "sample_image",
              "timestamp": "1315060510", "api_key": "ignored", "file": "ignored"}
    assert cloudinary_signature(params, "abcd") == "bfd09f95f331f558cbd1320e67aa8d488770583e"


def test_times_from_job_files_and_firestore_both_parse():
    from gaitedge.cloud import parse_time

    assert parse_time("2026-12-17T14:33:00+0530") == datetime(2026, 12, 17, 9, 3, tzinfo=timezone.utc)
    assert parse_time("2026-12-17T09:03:00.5Z").tzinfo is not None
    assert parse_time("not a time") is None


class _Response:
    def __init__(self, status=200, payload=None):
        self.status_code, self._payload = status, payload if payload is not None else {}
        self.ok = 200 <= status < 300
        self.content = b"{}"
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload


class _Session:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.replies.pop(0)


def test_firestore_rest_calls_have_the_shape_the_api_expects():
    from gaitedge.cloud import Firestore

    session = _Session([
        _Response(200, {}),
        _Response(200, [{"document": {"name": "projects/p/databases/(default)/documents/devices/d/commands/c1",
                                      "fields": {"action": {"stringValue": "get_logs"},
                                                 "status": {"stringValue": "pending"}}}},
                        {"readTime": "2026-12-17T00:00:00Z"}]),
        _Response(404, {}),
    ])
    fs = Firestore("p", lambda: "tok", session=session)
    fs.update("devices/d/commands/c1", {"status": "done", "result": "ok"})
    method, url, kwargs = session.calls[0]
    assert method == "PATCH" and url.endswith("/documents/devices/d/commands/c1")
    assert ("updateMask.fieldPaths", "status") in kwargs["params"]
    assert ("currentDocument.exists", "true") in kwargs["params"]
    assert kwargs["headers"]["Authorization"] == "Bearer tok"

    commands = fs.where_equal("devices/d", "commands", "status", "pending")
    assert commands == [{"action": "get_logs", "status": "pending", "_id": "c1",
                         "_name": "projects/p/databases/(default)/documents/devices/d/commands/c1"}]
    assert session.calls[1][1].endswith("/documents/devices/d:runQuery")
    assert fs.get("devices/d/walks/missing") is None      # 404 is "not there", not an error


def test_cloud_settings_are_checked(settings_factory):
    with pytest.raises(ValueError, match="cloudinary needs"):
        settings_factory(cloud__enabled=True)
    settings = settings_factory(cloud__enabled=True, cloud__upload_video=False)
    assert settings["cloud.enabled"] is True


# --------------------------------------------------------------------------
# syncing walks
# --------------------------------------------------------------------------
def test_an_analysed_walk_reaches_the_cloud_without_biometrics(cloud_agent):
    agent, firestore, cloudinary = cloud_agent
    job = _analysed_job(agent)

    agent._upload(agent.spool.next("upload"))

    done = agent.spool.jobs("done")
    assert [j.id for j in done] == [job.id]
    assert not (done[0].dir / "clip.mkv").exists()        # raw clip removed once delivered
    assert (done[0].dir / "overlay.mp4").exists()         # replay kept on the device
    doc = firestore.docs[f"devices/test-device/walks/{job.id}"]
    assert doc["summary"]["headline"] == "Steady walk"
    assert doc["geometry"] == {"speed_from": "floor marks"}
    assert "identity" not in doc and "events" not in doc  # no face data, no event list
    public_id = doc["video"]["public_id"]
    assert public_id.startswith(f"gaitedge/test-device/{job.id}-")  # unguessable suffix
    assert len(public_id) > len(f"gaitedge/test-device/{job.id}-") + 8
    assert public_id in cloudinary.videos
    assert done[0].data["cloud"]["synced_at"]


def test_a_cloud_outage_retries_and_never_loses_the_walk(cloud_agent):
    agent, firestore, cloudinary = cloud_agent
    job = _analysed_job(agent)
    firestore.fail_next = 1

    agent._upload(agent.spool.next("upload"))
    waiting = agent.spool.jobs("upload")
    assert [j.id for j in waiting] == [job.id]
    assert waiting[0].data["next_attempt_at"] > 0
    assert (waiting[0].dir / "clip.mkv").exists()
    # The video went up before the record failed; the retry reuses its name.
    first_id = waiting[0].data["cloud"]["public_id"]

    waiting[0].data["next_attempt_at"] = 0
    waiting[0].save()
    agent._upload(agent.spool.next("upload"))
    assert agent.spool.jobs("done")
    assert list(cloudinary.videos) == [first_id]


# --------------------------------------------------------------------------
# deleting
# --------------------------------------------------------------------------
def test_deleting_a_walk_removes_it_here_and_in_the_cloud(cloud_agent):
    agent, firestore, cloudinary = cloud_agent
    job = _analysed_job(agent)
    agent._upload(agent.spool.next("upload"))
    assert cloudinary.videos

    message = agent.delete_walk(job.id)
    assert "deleted on the device" in message
    assert agent._find_job(job.id) is None
    assert agent.cloud.pending_deletions() == 1          # survives being offline
    assert agent.cloud.process_deletions() == 1
    assert not cloudinary.videos
    assert f"devices/test-device/walks/{job.id}" not in firestore.docs
    assert agent.cloud.pending_deletions() == 0


def test_same_person_walks_reach_cloud_then_delete_as_a_group(cloud_agent):
    """End to end with fakes: two walks of one person and one of another are
    grouped on the people page, synced to the dashboard's Firestore records,
    then deleted as that person's group only."""
    from gaitedge import people_page, walks_page

    agent, firestore, cloudinary = cloud_agent
    jobs = []
    for person in (0, 0, 1):
        job = _analysed_job(agent)
        result = json.loads((job.dir / "result.json").read_text())
        embedding = [0.0] * 128
        embedding[person] = 1.0
        result["identity"]["faces"] = [{"embedding": embedding, "score": 0.9,
                                         "size_px": 60, "t": 1.0}]
        (job.dir / "result.json").write_text(json.dumps(result))
        jobs.append(job)
    while agent.spool.jobs("upload"):
        agent._upload(agent.spool.next("upload"))

    # Dashboard side: all three walk records arrived, with no face data.
    for job in jobs:
        doc = firestore.docs[f"devices/test-device/walks/{job.id}"]
        assert doc["summary"]["headline"] == "Steady walk"
        assert "identity" not in doc
    assert len(cloudinary.videos) == 3

    # People side: the same person's two walks form one group.
    page = people_page.routes(agent)[1]["/people/api/"].__self__
    groups = page.groups(0.5)["groups"]
    assert sorted(g["size"] for g in groups) == [1, 2]
    group = next(g for g in groups if g["size"] == 2)
    group_ids = [w["id"] for w in group["walks"]]
    assert sorted(group_ids) == sorted([jobs[0].id, jobs[1].id])

    # An invalid id stops the batch before anything is deleted.
    status, _, body = walks_page.post_routes(agent)["/walks/delete-many"](
        {"ids": [group_ids[0], "../etc"]})
    assert status == 400 and agent._find_job(group_ids[0]) is not None

    status, _, body = walks_page.post_routes(agent)["/walks/delete-many"](
        {"ids": group_ids})
    assert status == 200 and b"2 walk(s) deleted" in body
    assert agent.cloud.process_deletions() == 2
    for job in jobs[:2]:
        assert agent._find_job(job.id) is None
        assert f"devices/test-device/walks/{job.id}" not in firestore.docs
    assert agent._find_job(jobs[2].id) is not None
    assert f"devices/test-device/walks/{jobs[2].id}" in firestore.docs
    assert len(cloudinary.videos) == 1


def test_dashboard_can_request_batch_deletion(cloud_agent):
    from gaitedge.remote import CommandRunner

    agent, firestore, _ = cloud_agent
    first = _analysed_job(agent, "done")
    second = _analysed_job(agent, "done")
    command = _command(firestore, "delete_walks", walk_ids=[first.id, second.id])

    assert CommandRunner(agent, agent.cloud).run_pending() == 1
    doc = firestore.docs[f"devices/test-device/commands/{command}"]
    assert doc["status"] == "done" and "2 walk(s) deleted" in doc["result"]
    assert agent._find_job(first.id) is None
    assert agent._find_job(second.id) is None


def test_dashboard_delete_ungrouped_keeps_grouped_walks(cloud_agent):
    from gaitedge.remote import CommandRunner

    agent, firestore, _ = cloud_agent
    grouped = _analysed_job(agent)
    ungrouped = _analysed_job(agent)
    while agent.spool.jobs("upload"):
        agent._upload(agent.spool.next("upload"))
    agent.person_assignments.confirm([grouped.id], display_name="Anaisha", room="Study")

    # Even if the dashboard sends a stale grouped id, the device rechecks.
    command = _command(
        firestore, "delete_ungrouped_walks",
        walk_ids=[grouped.id, ungrouped.id])
    assert CommandRunner(agent, agent.cloud).run_pending() == 1
    doc = firestore.docs[f"devices/test-device/commands/{command}"]
    assert doc["status"] == "done"
    assert "1 walk(s) deleted" in doc["result"]
    assert "1 grouped walk(s) kept" in doc["result"]
    assert agent._find_job(grouped.id) is not None
    assert agent._find_job(ungrouped.id) is None
    assert agent.cloud.process_deletions() == 1
    assert f"devices/test-device/walks/{grouped.id}" in firestore.docs
    assert f"devices/test-device/walks/{ungrouped.id}" not in firestore.docs

    from pathlib import Path

    rules = (Path(__file__).resolve().parents[2] / "dashboard" /
             "firestore.rules").read_text()
    assert "delete_ungrouped_walks" in rules


def test_a_queued_deletion_waits_out_an_outage(cloud_agent):
    from gaitedge.cloud import CloudError

    agent, firestore, cloudinary = cloud_agent
    job = _analysed_job(agent)
    agent._upload(agent.spool.next("upload"))
    agent.delete_walk(job.id)

    firestore.fail_next = 1
    with pytest.raises(CloudError):
        agent.cloud.process_deletions()
    assert agent.cloud.pending_deletions() == 1
    agent.cloud.process_deletions()
    assert agent.cloud.pending_deletions() == 0 and not cloudinary.videos


def test_a_walk_being_analysed_is_not_deleted(cloud_agent):
    agent, _, _ = cloud_agent
    job = agent.spool.new_job("test-device")
    agent.spool.move(job, "processing", "analysis started")
    with pytest.raises(RuntimeError, match="being analysed"):
        agent.delete_walk(job.id)
    with pytest.raises(ValueError):
        agent.delete_walk("../etc")


def test_clearing_deletes_every_stored_walk_but_not_work_in_progress(cloud_agent):
    agent, firestore, cloudinary = cloud_agent
    first = _analysed_job(agent)
    agent._upload(agent.spool.next("upload"))
    _analysed_job(agent, "failed")
    pending = agent.spool.new_job("test-device")
    agent.spool.move(pending, "pending", "recorded")
    busy = agent.spool.new_job("test-device")
    agent.spool.move(busy, "processing", "analysis started")
    (agent.settings.root / "lens.json").write_text("{}")   # calibration is kept

    message = agent.clear_walks()
    assert "3 walk(s) deleted" in message and "1 being recorded or analysed" in message
    assert [j.id for j in agent.spool.jobs("processing")] == [busy.id]
    assert not agent.spool.jobs("done") and not agent.spool.jobs("pending")
    assert (agent.settings.root / "lens.json").exists()
    agent.cloud.process_deletions()
    assert f"devices/test-device/walks/{first.id}" not in firestore.docs
    assert not cloudinary.videos


def test_deleting_works_without_the_cloud(settings_factory):
    from gaitedge.agent import Agent

    agent = Agent(settings_factory())
    job = _analysed_job(agent, "done")
    assert agent.delete_walk(job.id) == "deleted on the device"
    with pytest.raises(LookupError):
        agent.delete_walk(job.id)


# --------------------------------------------------------------------------
# remote actions
# --------------------------------------------------------------------------
def _command(firestore, action, minutes_ago=0, **extra):
    created = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()
    command_id = f"c{len(firestore.docs)}"
    firestore.docs[f"devices/test-device/commands/{command_id}"] = {
        "action": action, "status": "pending", "created_at": created, **extra}
    return command_id


def test_dashboard_actions_run_once_and_report_back(cloud_agent):
    from gaitedge.remote import CommandRunner

    agent, firestore, _ = cloud_agent
    job = _analysed_job(agent, "done")
    pause = _command(firestore, "pause_recording")
    delete = _command(firestore, "delete_walk", walk_id=job.id)
    bogus = _command(firestore, "rm_rf")
    stale = _command(firestore, "restart_service", minutes_ago=60)
    old_delete = _command(firestore, "delete_walk", minutes_ago=600, walk_id="gone")

    runner = CommandRunner(agent, agent.cloud)
    assert runner.run_pending() == 5
    docs = {k.rsplit("/", 1)[-1]: v for k, v in firestore.docs.items() if "/commands/" in k}
    assert docs[pause]["status"] == "done" and agent.recording_paused
    assert agent.recording_status()["paused"] is True
    assert docs[delete]["status"] == "done" and agent._find_job(job.id) is None
    assert docs[bogus]["status"] == "rejected"
    assert docs[stale]["status"] == "expired"             # a day-old restart never fires
    assert not agent.stop.is_set()
    assert docs[old_delete]["status"] == "done"           # deletions never expire
    assert runner.run_pending() == 0                      # nothing runs twice


def test_pause_survives_a_restart_and_restart_is_reported_first(cloud_agent, settings_factory):
    from gaitedge.agent import Agent
    from gaitedge.remote import CommandRunner

    agent, firestore, _ = cloud_agent
    agent.set_recording_paused(True, by="dashboard")
    again = Agent(agent.settings)
    assert again.recording_paused
    assert any(i["code"] == "recording_paused" for i in again.health_status()["issues"])

    restart = _command(firestore, "restart_service")
    CommandRunner(agent, agent.cloud).run_pending()
    assert firestore.docs[f"devices/test-device/commands/{restart}"]["status"] == "done"
    assert agent.stop.is_set() and agent._restart_reason


def test_get_logs_returns_recent_lines(cloud_agent):
    import logging

    from gaitedge.remote import CommandRunner

    agent, firestore, _ = cloud_agent
    logging.getLogger("gaitedge").setLevel(logging.INFO)
    logging.getLogger("gaitedge").info("hello from the test")
    logs = _command(firestore, "get_logs")
    CommandRunner(agent, agent.cloud).run_pending()
    assert "hello from the test" in firestore.docs[f"devices/test-device/commands/{logs}"]["output"]


def test_status_reaches_the_dashboard(cloud_agent):
    agent, firestore, _ = cloud_agent
    agent.push_cloud_status(force=True)
    doc = firestore.docs["devices/test-device"]
    assert doc["device_id"] == "test-device" and "health" in doc and "recording" in doc
    assert doc["health"]["cloud"]["enabled"] is True


def test_older_walks_can_be_sent_once_the_cloud_is_on(cloud_agent):
    agent, _, _ = cloud_agent
    _analysed_job(agent, "done")
    assert agent.queue_existing_for_cloud() == 1
    assert len(agent.spool.jobs("upload")) == 1


# --------------------------------------------------------------------------
# the walks page
# --------------------------------------------------------------------------
def test_walks_page_deletes_clears_and_pauses_from_the_device(settings_factory):
    from gaitedge import calibrate_page, walks_page
    from gaitedge.agent import Agent
    from gaitedge.preview import Preview

    agent = Agent(settings_factory())
    first = _analysed_job(agent, "done")
    _analysed_job(agent, "done")
    get, post = calibrate_page.routes(agent)
    walks_get, prefix = walks_page.routes(agent)
    get.update(walks_get)
    post.update(walks_page.post_routes(agent))
    preview = Preview(host="127.0.0.1", port=0, fps=5, width=320, status=lambda: {},
                      get_routes=get, post_routes=post, prefix_routes=prefix)
    base = f"http://127.0.0.1:{preview.port}"

    def call(path, body):
        request = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as reply:
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    try:
        assert b"Clear all walks" in urllib.request.urlopen(base + "/walks").read()
        assert call("/walks/delete", {"id": first.id})[0] == 200
        assert call("/walks/delete", {"id": first.id})[0] == 404
        assert call("/walks/delete", {"id": "../../etc"})[0] == 400
        assert call("/walks/clear", {})[0] == 400              # must be confirmed
        status, reply = call("/walks/clear", {"confirm": "clear"})
        assert status == 200 and "1 walk(s) deleted" in reply["message"]
        assert call("/walks/recording", {"paused": True})[0] == 200
        assert agent.recording_paused
        listing = json.loads(urllib.request.urlopen(base + "/walks/list").read())
        assert listing["jobs"] == [] and listing["recording_status"]["paused"] is True
    finally:
        preview.close()


def test_concurrent_delete_waits_for_an_upload(cloud_agent):
    agent, firestore, cloudinary = cloud_agent
    job = _analysed_job(agent)
    upload_job = agent.spool.next("upload")
    agent._job_lock.acquire()
    result = {}
    worker = threading.Thread(target=lambda: result.update(msg=agent.delete_walk(job.id)))
    worker.start()
    worker.join(0.3)
    assert worker.is_alive()                               # blocked behind the "upload"
    agent._job_lock.release()
    worker.join(5)
    assert "deleted" in result["msg"]
    agent._upload(upload_job)                              # the upload then finds it gone
    assert not agent.spool.jobs("done")
    assert not any("/walks/" in k for k in firestore.docs)


# --------------------------------------------------------------------------
# staff-confirmed people dashboard
# --------------------------------------------------------------------------
def test_person_assignments_extend_one_group_and_reject_conflicts(tmp_path):
    from gaitedge.person_groups import PersonAssignments

    assignments = PersonAssignments(tmp_path)
    group_id, created = assignments.confirm(["walk-1", "walk-2"])
    assert created and group_id.startswith("grp_")
    same_id, created = assignments.confirm(["walk-2", "walk-3"])
    assert same_id == group_id and not created
    assert assignments.assignment_for("walk-3")["person_group_id"] == group_id

    other_id, _ = assignments.confirm(["walk-9"])
    with pytest.raises(ValueError, match="different groups"):
        assignments.confirm(["walk-3", "walk-9"])
    assignments.remove_walks(["walk-1", "walk-2", "walk-3"])
    assert assignments.assignment_for("walk-3") is None
    assert assignments.assignment_for("walk-9")["person_group_id"] == other_id


def _summary_walk(day, *, speed=1.0, cadence=100.0, eligible=True,
                  provisional=False, measurement_hash="hash-1", strides=None,
                  suffix=""):
    return {
        "_id": f"walk-{day}-{speed}-{eligible}-{provisional}-{suffix}",
        "device_id": "test-device",
        "created_at": f"2026-12-{day:02d}T09:00:00+00:00",
        "created_at_local": f"2026-12-{day:02d}T09:00:00-0800",
        "summary": {"is_walk": True, "baseline_eligible": eligible,
                    "low_confidence": False,
                    "strides_valid": strides if strides is not None else (2 if provisional else 8)},
        "metrics": {"gait_speed_mps": speed, "cadence_spm": cadence},
        "walk_zone": {"measurement_hash": measurement_hash,
                      "baseline_min_strides": 4},
        "baseline_eligible": eligible,
        "provisional": provisional,
    }


def test_person_summary_baseline_freezes_and_provisional_walks_do_not_count():
    from gaitedge.person_groups import person_summary

    walks = [
        _summary_walk(1, speed=1.00), _summary_walk(1, speed=1.02),
        _summary_walk(2, speed=0.98), _summary_walk(2, speed=1.01),
        _summary_walk(3, speed=0.99),
        _summary_walk(4, speed=0.50, eligible=False, provisional=True),
        _summary_walk(5, speed=0.90), _summary_walk(6, speed=0.91),
        _summary_walk(7, speed=0.89), _summary_walk(8, speed=0.90),
    ]
    summary = person_summary("pilot-1", "grp_test", walks,
                             now=datetime(2026, 12, 9, 12, tzinfo=timezone.utc))
    assert summary["walk_count"] == 10
    assert summary["usable_walk_count"] == 9
    assert summary["provisional_walk_count"] == 1
    assert summary["baseline"]["status"] == "formed"
    assert summary["baseline"]["eligible_walks"] == 5
    assert summary["baseline"]["distinct_days"] == 3
    assert summary["baseline"]["speed_mps_median"] == 0.995
    assert summary["recent"]["eligible_walks"] == 4
    assert summary["recent"]["speed_mps_median"] == 0.9
    assert summary["recent"]["speed_change_mps"] == -0.095
    assert summary["confidence"] == "high"


def test_person_summary_baseline_forming_restarts_on_measurement_change():
    from gaitedge.person_groups import person_summary

    walks = [_summary_walk(1), _summary_walk(2),
             _summary_walk(3, measurement_hash="hash-2")]
    summary = person_summary("pilot-1", "grp_test", walks)
    assert summary["baseline"]["status"] == "forming"
    assert summary["baseline"]["eligible_walks"] == 1
    assert summary["baseline"]["measurement_hash"] == "hash-2"
    assert summary["recent"]["speed_mps_median"] is None


def test_confirmed_group_syncs_person_summary_without_biometrics(cloud_agent):
    agent, firestore, _ = cloud_agent
    jobs = []
    for day in (1, 2):
        job = _analysed_job(agent)
        result = json.loads((job.dir / "result.json").read_text())
        result["summary"]["baseline_eligible"] = True
        (job.dir / "result.json").write_text(json.dumps(result))
        job.data["created_at"] = f"2026-12-{day:02d}T09:00:00-0800"
        job.data["summary"] = result["summary"]
        job.save()
        jobs.append(job)
    while agent.spool.jobs("upload"):
        agent._upload(agent.spool.next("upload"))
    assert not any("/people/" in path for path in firestore.docs)

    confirmed = agent.confirm_person_group([job.id for job in jobs])
    group_id = confirmed["person_group_id"]
    assert confirmed["queued"] == 2
    while agent.spool.jobs("upload"):
        agent._upload(agent.spool.next("upload"))

    for job in jobs:
        doc = firestore.docs[f"devices/test-device/walks/{job.id}"]
        assert doc["facility_id"] == "pilot-1"
        assert doc["person_group_id"] == group_id
        assert doc["grouping_status"] == "confirmed"
        assert doc["baseline_eligible"] is True
        assert "identity" not in doc
    person_path = f"facilities/pilot-1/people/{group_id}"
    person = firestore.docs[person_path]
    assert person["walk_count"] == 2
    assert person["usable_walk_count"] == 2
    assert person["baseline"]["status"] == "forming"
    assert person["baseline"]["eligible_walks"] == 2
    assert "identity" not in person and "faces" not in person

    # Staff naming survives the next device summary rebuild.
    firestore.docs[person_path].update(display_name="Test Resident", room="12")
    agent.cloud.sync_people()
    assert firestore.docs[person_path]["display_name"] == "Test Resident"
    assert firestore.docs[person_path]["status"] == "named"

    agent.delete_walk(jobs[0].id)
    assert agent.cloud.process_deletions() == 1
    assert firestore.docs[person_path]["walk_count"] == 1
    agent.delete_walk(jobs[1].id)
    assert agent.cloud.process_deletions() == 1
    assert person_path not in firestore.docs


def test_dashboard_declares_collection_group_index_for_person_walks():
    from pathlib import Path

    indexes_path = (Path(__file__).resolve().parents[2] / "dashboard" /
                    "firestore.indexes.json")
    config = json.loads(indexes_path.read_text())
    override = next(
        item for item in config["fieldOverrides"]
        if item["collectionGroup"] == "walks"
        and item["fieldPath"] == "person_group_id"
    )
    scopes = {(item.get("order"), item["queryScope"])
              for item in override["indexes"] if "order" in item}
    assert ("ASCENDING", "COLLECTION_GROUP") in scopes
    assert ("ASCENDING", "COLLECTION") in scopes


def test_local_name_room_syncs_and_newer_dashboard_correction_wins(cloud_agent):
    agent, firestore, _ = cloud_agent
    job = _analysed_job(agent)
    while agent.spool.jobs("upload"):
        agent._upload(agent.spool.next("upload"))

    confirmed = agent.confirm_person_group(
        [job.id], display_name="Test Vishal", room="Garage")
    group_id = confirmed["person_group_id"]
    assert confirmed["display_name"] == "Test Vishal"
    assert confirmed["room"] == "Garage"
    while agent.spool.jobs("upload"):
        agent._upload(agent.spool.next("upload"))

    person_path = f"facilities/pilot-1/people/{group_id}"
    person = firestore.docs[person_path]
    assert person["display_name"] == "Test Vishal"
    assert person["room"] == "Garage"
    assert person["status"] == "named"
    assert person["naming_source"] == "device"

    # A newer dashboard correction is not overwritten by device rebuilds.
    firestore.docs[person_path].update(
        display_name="Vishal Sharda", room="Home",
        naming_updated_at="2999-01-01T00:00:00+00:00",
        naming_source="dashboard")
    agent.cloud.sync_people()
    assert firestore.docs[person_path]["display_name"] == "Vishal Sharda"
    assert firestore.docs[person_path]["room"] == "Home"
    assert firestore.docs[person_path]["naming_source"] == "dashboard"


def test_person_summary_pools_two_stride_walks_by_day():
    from gaitedge.person_groups import person_summary

    walks = []
    for day, speed in ((1, 0.82), (2, 0.80), (3, 0.84)):
        for i in range(3):
            walks.append(_summary_walk(
                day, speed=speed, eligible=False, provisional=True,
                strides=2, suffix=str(i)))
    summary = person_summary("pilot-1", "grp_test", walks,
                             now=datetime(2026, 12, 4, 12, tzinfo=timezone.utc))
    assert summary["baseline"]["status"] == "formed"
    assert summary["baseline"]["contributing_days"] == 3
    assert summary["baseline"]["total_strides"] == 18
    assert summary["baseline"]["speed_mps_median"] == 0.82

    one_walk = person_summary("pilot-1", "grp_test", walks[:1])
    assert one_walk["baseline"]["status"] == "forming"
    assert one_walk["baseline"]["contributing_days"] == 0


def test_person_summary_baseline_waits_until_day_ends():
    from gaitedge.person_groups import person_summary

    walks = []
    for day in (1, 2, 3):
        for i in range(3):
            walks.append(_summary_walk(day, eligible=False, provisional=True,
                                       strides=2, suffix=str(i)))
    same_day = person_summary(
        "pilot-1", "grp_test", walks,
        now=datetime(2026, 12, 4, 3, tzinfo=timezone.utc))  # Dec 3 evening PT
    assert same_day["baseline"]["status"] == "forming"
    assert same_day["baseline"]["contributing_days"] == 2
    next_day = person_summary(
        "pilot-1", "grp_test", walks,
        now=datetime(2026, 12, 4, 12, tzinfo=timezone.utc))
    assert next_day["baseline"]["status"] == "formed"
    assert next_day["baseline"]["contributing_days"] == 3


def test_person_summary_ignores_interrupted_walks_for_pooling():
    from gaitedge.person_groups import person_summary

    walks = []
    for day in (1, 2, 3):
        for i in range(3):
            walk = _summary_walk(day, eligible=False, provisional=True,
                                 strides=2, suffix=str(i))
            walk["summary"]["interrupted"] = True
            walks.append(walk)
    summary = person_summary(
        "pilot-1", "grp_test", walks,
        now=datetime(2026, 12, 4, 12, tzinfo=timezone.utc))
    assert summary["baseline"]["status"] == "forming"
    assert summary["baseline"]["contributing_days"] == 0
    assert summary["provisional_walk_count"] == 0


def test_people_summaries_sync_at_startup_then_hourly(cloud_agent, monkeypatch):
    from gaitedge.cloud import CloudError

    agent, _, _ = cloud_agent
    calls = []

    def sync_people():
        calls.append(1)
        return 0

    monkeypatch.setattr(agent.cloud, "sync_people", sync_people)
    assert agent.settings["cloud.people_sync_s"] == 3600
    assert agent.sync_people_periodically(now=100.0) is True
    assert agent.sync_people_periodically(now=100.0 + 3599) is False
    assert agent.sync_people_periodically(now=100.0 + 3600) is True
    assert len(calls) == 2

    def fail():
        calls.append(1)
        raise CloudError("offline")

    monkeypatch.setattr(agent.cloud, "sync_people", fail)
    with pytest.raises(CloudError):
        agent.sync_people_periodically(now=100.0 + 7200)
    assert agent.sync_people_periodically(now=100.0 + 7200 + 599) is False
    monkeypatch.setattr(agent.cloud, "sync_people", sync_people)
    assert agent.sync_people_periodically(now=100.0 + 7200 + 600) is True


def test_delete_failed_walks_keeps_done_and_pending(cloud_agent):
    from gaitedge import walks_page
    from gaitedge.remote import CommandRunner

    agent, firestore, _ = cloud_agent
    done = _analysed_job(agent)
    agent._upload(agent.spool.next("upload"))
    failed = [_analysed_job(agent, "failed"), _analysed_job(agent, "failed")]
    pending = agent.spool.new_job("test-device")
    agent.spool.move(pending, "pending", "recorded")

    status, _, body = walks_page.post_routes(agent)["/walks/delete-failed"](
        {"confirm": "delete-failed"})
    assert status == 200 and b"2 failed walk(s) deleted" in body
    assert agent._find_job(done.id) is not None
    assert agent._find_job(pending.id) is not None
    assert all(agent._find_job(job.id) is None for job in failed)
    assert f"devices/test-device/walks/{done.id}" in firestore.docs
    assert agent.cloud.process_deletions() == 2

    # Cloud command uses the same failed-only path.
    failed_again = _analysed_job(agent, "failed")
    command = _command(firestore, "delete_failed_walks")
    assert CommandRunner(agent, agent.cloud).run_pending() == 1
    doc = firestore.docs[f"devices/test-device/commands/{command}"]
    assert doc["status"] == "done" and "1 failed walk(s) deleted" in doc["result"]
    assert agent._find_job(done.id) is not None
    assert agent._find_job(failed_again.id) is None

    from pathlib import Path
    rules = (Path(__file__).resolve().parents[2] / "dashboard" /
             "firestore.rules").read_text()
    assert "delete_failed_walks" in rules
