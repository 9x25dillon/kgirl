"""Start the optional edge resources that back a kgirl daemon.

The resources are deliberately existing commands: kgirl-pocket watch owns the
Pixel USB forward and ~/.kgirl/pocket.json, kgirl-vault run handles the
Omarchy vault when it is mounted, and kgirl-index-sync --no-refresh keeps
the router copy of the search index current. Missing hardware is a normal
skipped state, not a daemon startup failure.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any


_RESOURCE_COMMANDS: dict[str, tuple[str, ...]] = {
    "pocket": ("kgirl-pocket", "watch"),
    "vault": ("kgirl-vault", "run"),
    "router": ("kgirl-index-sync", "--no-refresh"),
}


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except (OSError, ValueError):
        return False
    return True


def _old_pid(path: Path) -> int | None:
    try:
        pid = int(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None
    return pid if _pid_alive(pid) else None


def _spawn(name: str, command: tuple[str, ...], root: Path) -> dict[str, Any]:
    executable = shutil.which(command[0])
    if executable is None:
        return {"state": "skipped", "reason": f"{command[0]} is not on PATH", "command": list(command)}

    state = root / "edge"
    try:
        state.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {"state": "error", "reason": str(exc), "command": list(command)}
    pid_path = state / f"{name}.pid"
    existing = _old_pid(pid_path)
    if existing is not None:
        return {"state": "running", "pid": existing, "command": list(command)}

    log_path = state / f"{name}.log"
    env = os.environ.copy()
    env.setdefault("KGIRL_HOME", str(root))
    log = None
    try:
        log = log_path.open("a", encoding="utf-8")
        process = subprocess.Popen(
            [executable, *command[1:]],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            env=env,
        )
    except (OSError, ValueError) as exc:
        return {"state": "error", "reason": str(exc), "command": list(command)}
    finally:
        if log is not None:
            log.close()
    try:
        pid_path.write_text(str(process.pid) + "\n", encoding="ascii")
    except OSError:
        return {"state": "started", "pid": process.pid, "command": list(command),
                "reason": "started but could not persist the pid file"}
    return {"state": "started", "pid": process.pid, "command": list(command)}


def start_edge_resources(home: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Start the Pixel watcher, vault backup, and router sync for a daemon.

    KGIRL_EDGE_AUTOSTART=0 disables all three child processes. With the
    default enabled mode, each command is resolved from PATH and launched
    detached. kgirl-pocket watch waits harmlessly for a USB-connected
    phone, while the vault and router commands already skip absent disks or
    cables. No mount, sudo, adb, or network command is issued by this
    coordinator itself.
    """
    root = Path(home or os.environ.get("KGIRL_HOME", "~/.kgirl")).expanduser()
    if os.environ.get("KGIRL_EDGE_AUTOSTART", "1").strip() == "0":
        return {"enabled": False, "home": str(root), "resources": {}}
    resources = {
        name: _spawn(name, command, root)
        for name, command in _RESOURCE_COMMANDS.items()
    }
    result = {"enabled": True, "home": str(root), "resources": resources}
    try:
        state = root / "edge" / "startup.json"
        state.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError:
        pass
    return result


def read_edge_resources(home: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Read the last startup result without starting or contacting any resource."""
    root = Path(home or os.environ.get("KGIRL_HOME", "~/.kgirl")).expanduser()
    try:
        data = json.loads((root / "edge" / "startup.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"enabled": None, "home": str(root), "resources": {}}
    return data if isinstance(data, dict) else {"enabled": None, "home": str(root), "resources": {}}
