"""`kgirl-studio`: start the one unified UI (Nexus console + Studio) with the workstation defaults.

There is a single server and a single front end, `kgirl.harness.console`. This entry point only fills in the
environment a desktop launch lacks, starts the console on the Studio port, and opens the browser.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

DEFAULT_PORT = 8770


def workstation_env(environ=os.environ) -> None:
    """The defaults of the `kgirl` shell launcher, for launches that did not come through it. Anything already
    set wins."""
    home = Path(environ.setdefault("KGIRL_HOME", str(Path.home() / ".kgirl"))).expanduser()
    chunks = home / "chunks" / "all"
    if "KGIRL_CHUNKS_DB" not in environ and (chunks / "all-repos.db").is_file() and (chunks / "all-repos.kgvm").is_file():
        environ["KGIRL_CHUNKS_DB"] = str(chunks / "all-repos.db")
        environ["KGIRL_MATRIX"] = str(chunks / "all-repos.kgvm")
    environ.setdefault("KGIRL_MIND_CTX", "16384")
    checkout = Path(__file__).resolve().parents[3]
    if (checkout / "pyproject.toml").is_file():
        environ.setdefault("KGIRL_CODE", str(checkout))


def running_app(port: int) -> str | None:
    """The app name answering /health on this port, or None."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
            return json.loads(r.read()).get("app")
    except (OSError, ValueError, AttributeError):
        return None


def start_services() -> bool:
    """Bring up the shared daemon, which starts the Pixel, Vault and router helpers. A running daemon is left
    alone: a restart would drop the other CLIs and their jobs. Runs through the `kgirl` launcher, so the daemon
    gets its usual code and settings and not this app's."""
    kgirl = os.environ.get("KGIRL_LAUNCHER") or shutil.which("kgirl") or str(Path.home() / ".local/bin/kgirl")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    try:
        if subprocess.run([kgirl, "daemon", "status"], env=env, timeout=30, check=False).returncode == 0:
            return True
        print("starting the kgirl daemon...", flush=True)
        if subprocess.run([kgirl, "daemon", "start"], env=env, timeout=120, check=False).returncode == 0:
            return True
        why = "see the lines above"
    except (OSError, subprocess.TimeoutExpired) as exc:
        why = str(exc)
    print(f"the kgirl daemon did not start ({why}); the UI still works without it")
    return False


def window_command(url: str, app: bool) -> list[str]:
    """A window of its own when a Chromium-family browser is installed, otherwise a tab in the default browser."""
    if app:
        for name in ("chromium", "brave", "google-chrome-stable", "microsoft-edge-stable"):
            if shutil.which(name):
                return [name, f"--app={url}"]
    return ["xdg-open", url]


def _open_browser(port: int, app: bool = False, wait_s: float = 30.0) -> None:
    deadline = time.monotonic() + wait_s
    while running_app(port) is None:
        if time.monotonic() > deadline:
            return
        time.sleep(0.25)
    try:
        subprocess.Popen(window_command(f"http://127.0.0.1:{port}/", app), stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as exc:
        print(f"could not open a window ({exc}): visit http://127.0.0.1:{port}/")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kgirl-studio", description="kgirl Nexus Studio: every kgirl tool in one local UI")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--home", help="state directory (default $KGIRL_HOME or ~/.kgirl)")
    ap.add_argument("--dir", help="project directory kgirl may read and, with your approval, change")
    ap.add_argument("--open", action="store_true", help="open the UI in the browser once it answers")
    ap.add_argument("--app", action="store_true", help="open the UI in a window of its own")
    ap.add_argument("--services", action="store_true", help="first start the kgirl daemon and its helpers if they are down")
    args = ap.parse_args(argv)
    if args.services:
        start_services()

    app = running_app(args.port)
    if app:
        if app == "kgirl-nexus-studio":
            print(f"kgirl Nexus Studio is already running on http://127.0.0.1:{args.port}/")
            if args.open or args.app:
                _open_browser(args.port, args.app)
            return 0
        print(f"port {args.port} is in use by {app}: stop it first, or choose another --port")
        return 1

    if args.home:
        os.environ["KGIRL_HOME"] = str(Path(args.home).expanduser())
    workstation_env()
    if args.open or args.app:
        threading.Thread(target=_open_browser, args=(args.port, args.app), daemon=True).start()
    from ..harness.cli import main as harness
    cmd = ["--home", os.environ["KGIRL_HOME"], "console", "--port", str(args.port)]
    return harness([*cmd, *(["--dir", args.dir] if args.dir else [])])


if __name__ == "__main__":
    raise SystemExit(main())
