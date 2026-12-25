"""Actions the dashboard may ask this device to carry out.

The dashboard writes a command document; the device polls for pending ones
and runs only the actions listed in :data:`ACTIONS`. Anything else is marked
``rejected``. The same names are allowed in ``dashboard/firestore.rules``.

Actions that only make sense "now" (restart, pause, fetch logs) expire: a
restart queued while the device was offline for a day should not fire the
moment it reconnects. Deletions never expire -- a request to delete data must
be honoured whenever the device next hears it.
"""
from __future__ import annotations

import collections
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Callable, Optional

from .cloud import CloudError, parse_time

if TYPE_CHECKING:  # pragma: no cover
    from .agent import Agent
    from .cloud import CloudSync

log = logging.getLogger("gaitedge")

#: action -> does it expire?
ACTIONS = {
    "refresh_status": True,
    "get_logs": True,
    "pause_recording": True,
    "resume_recording": True,
    "restart_service": True,
    "retry_uploads": True,
    "sync_existing": True,
    "delete_walk": False,
    "delete_walks": False,
    "delete_ungrouped_walks": False,
    "delete_failed_walks": False,
    "clear_walks": False,
}
EXPIRE_S = 15 * 60


class LogBuffer(logging.Handler):
    """The last few hundred log lines, for the ``get_logs`` action."""

    def __init__(self, lines: int = 400):
        super().__init__(level=logging.INFO)
        self.lines: collections.deque = collections.deque(maxlen=lines)
        self.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)s %(threadName)s: %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(self.format(record))
        except Exception:  # noqa: BLE001 - logging must never raise
            pass

    def text(self) -> str:
        return "\n".join(self.lines)


_BUFFER: Optional[LogBuffer] = None


def shared_log_buffer() -> LogBuffer:
    """The one buffer attached to the ``gaitedge`` logger, created on first use."""
    global _BUFFER
    if _BUFFER is None:
        _BUFFER = LogBuffer()
        logging.getLogger("gaitedge").addHandler(_BUFFER)
    return _BUFFER


class CommandRunner:
    def __init__(self, agent: "Agent", cloud: "CloudSync",
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        self.agent = agent
        self.cloud = cloud
        self.now = now

    def run_pending(self) -> int:
        """Run every pending command once; returns how many were handled."""
        handled = 0
        for command in self.cloud.pending_commands():
            self.run(command)
            handled += 1
        return handled

    def run(self, command: dict) -> None:
        command_id = command["_id"]
        action = command.get("action")
        if action not in ACTIONS:
            self.cloud.finish_command(command_id, "rejected",
                                      result=f"unknown action {action!r}")
            return
        created = parse_time(command.get("created_at"))
        if ACTIONS[action] and created is not None and \
                (self.now() - created).total_seconds() > EXPIRE_S:
            self.cloud.finish_command(
                command_id, "expired",
                result="not run: requested more than 15 minutes before the device "
                       "received it; ask again if it is still needed")
            return
        log.info("remote command %s: %s %s", command_id, action,
                 command.get("walk_id") or "")
        self.cloud.start_command(command_id)
        restart = False
        try:
            result, output = self._do(action, command)
            status = "done"
            restart = action == "restart_service"
        except (ValueError, LookupError, RuntimeError, OSError) as exc:
            result, output, status = str(exc), None, "failed"
        # Written before a restart, or the restarted service would run it again.
        self.cloud.finish_command(command_id, status, result=result, output=output)
        if restart:
            self.agent.request_restart("requested from the dashboard")

    def _do(self, action: str, command: dict) -> tuple[str, Optional[str]]:
        agent = self.agent
        if getattr(agent, "view_only", False) and action in (
                "pause_recording", "resume_recording", "restart_service"):
            raise RuntimeError(
                "device is in view-only mode with the camera off; stop that "
                "session and start the normal service to record")
        if action == "refresh_status":
            agent.push_cloud_status(force=True)
            return "status updated", None
        if action == "get_logs":
            return "recent log lines attached", agent.log_buffer.text()
        if action == "pause_recording":
            agent.set_recording_paused(True, by="dashboard")
            return "recording paused; queued walks are still analysed", None
        if action == "resume_recording":
            agent.set_recording_paused(False, by="dashboard")
            return "recording resumed", None
        if action == "restart_service":
            return "restarting now; back in about 30 seconds", None
        if action == "retry_uploads":
            n = agent.retry_uploads()
            return f"{n} waiting upload(s) will be retried now", None
        if action == "sync_existing":
            n = agent.queue_existing_for_cloud()
            return f"{n} stored walk(s) queued for upload", None
        if action == "delete_walk":
            walk_id = str(command.get("walk_id") or "")
            if not walk_id:
                raise ValueError("no walk_id given")
            return agent.delete_walk(walk_id), None
        if action in ("delete_walks", "delete_ungrouped_walks"):
            walk_ids = command.get("walk_ids")
            if not isinstance(walk_ids, list) or not walk_ids:
                raise ValueError("no walk_ids given")
            if action == "delete_ungrouped_walks":
                return agent.delete_ungrouped_walks(walk_ids), None
            return agent.delete_walks(walk_ids), None
        if action == "delete_failed_walks":
            return agent.delete_failed_walks(), None
        if action == "clear_walks":
            return agent.clear_walks(), None
        raise ValueError(f"unknown action {action!r}")


def poll_once(runner: CommandRunner) -> Optional[str]:
    """One poll, never raising; returns an error message, or None."""
    try:
        runner.run_pending()
        return None
    except CloudError as exc:
        return str(exc)
