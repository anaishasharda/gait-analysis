def test_spool_move_retries_transient_windows_lock(tmp_path, monkeypatch):
    from gaitedge import spool as spool_module
    from gaitedge.spool import Spool

    spool = Spool(tmp_path / "spool")
    job = spool.new_job("test-device")
    real_replace = spool_module.os.replace
    calls = {"count": 0}

    def flaky_replace(source, target):
        if str(source).endswith("job.json.tmp"):
            return real_replace(source, target)
        calls["count"] += 1
        if calls["count"] < 3:
            raise PermissionError(5, "Access is denied")
        return real_replace(source, target)

    monkeypatch.setattr(spool_module.os, "replace", flaky_replace)
    moved = spool.move(job, "upload", "queued")
    assert calls["count"] == 3
    assert moved.dir.parent.name == "upload"
    assert moved.dir.is_dir()


def test_remote_command_oserror_fails_command_not_cloud_thread():
    from gaitedge.remote import CommandRunner

    class Agent:
        view_only = False

        def queue_existing_for_cloud(self):
            raise PermissionError(5, "Access is denied")

    class Cloud:
        def __init__(self):
            self.finished = None

        def start_command(self, command_id):
            pass

        def finish_command(self, command_id, status, result=None, output=None):
            self.finished = (command_id, status, result)

    cloud = Cloud()
    CommandRunner(Agent(), cloud).run(
        {"_id": "cmd1", "action": "sync_existing", "created_at": None})
    assert cloud.finished[1] == "failed"
    assert "Access is denied" in cloud.finished[2]
