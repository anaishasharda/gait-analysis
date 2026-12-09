"""Device health checks that do not depend on a server being present.

The heartbeat payload is the contract with whatever watches the fleet: a
server, a small monitoring endpoint, or an uptime service. That watcher is
responsible for alerting when heartbeats stop, because a device that has lost
power or network cannot send its own offline alert.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Optional

_CLOCK_CACHE: tuple[float, Optional[bool]] = (0.0, None)


def clock_synchronized() -> Optional[bool]:
    """True/False when systemd can say, None when it cannot be checked."""
    global _CLOCK_CACHE
    now = time.monotonic()
    if now - _CLOCK_CACHE[0] < 60:
        return _CLOCK_CACHE[1]
    result: Optional[bool] = None
    if Path("/run/systemd/timesync/synchronized").exists():
        result = True
    else:
        try:
            out = subprocess.run(
                ["timedatectl", "show", "-p", "NTPSynchronized", "--value"],
                capture_output=True, text=True, timeout=2, check=False)
            value = out.stdout.strip().lower()
            if value in ("yes", "true"):
                result = True
            elif value in ("no", "false"):
                result = False
        except (OSError, subprocess.SubprocessError):
            result = None
    _CLOCK_CACHE = (now, result)
    return result


def issue(code: str, severity: str, message: str) -> dict:
    return {"code": code, "severity": severity, "message": message}


def overall(issues: list[dict]) -> str:
    if any(i["severity"] == "error" for i in issues):
        return "error"
    if issues:
        return "warning"
    return "ok"
