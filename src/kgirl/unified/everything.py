"""Start or stop the whole of kgirl together: `kgirl-unified up` and `kgirl-unified down`.

Each part runs as a systemd user service named in UNITS, so it keeps going after this exits and has a log
(`journalctl --user -u NAME`). Parts already running from somewhere else are left alone and named in the report.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from .registry import flot_home
from .state import read, remember

SOURCE = Path(__file__).resolve().parents[2]
UNITS = {"voice": "kgirl-voicebox", "studio": "kgirl-unified-studio", "companion": "kgirl-companion"}
VOICE_PORT, STUDIO_PORT, LARGE_PORT = 17493, 8770, 8082
LARGE, REST, EXPERT, LEARN = "kgirl-qwen4", "kgirl-large-rest", "kgirl-expert", "kgirl-expert-night"
# Nightly training was set up with the graphics card free, and the large model fills it, so it steps aside.
_REST = (f"systemctl --user -q is-active {LARGE} || exit 0; systemctl --user stop {LARGE}; sleep 600; "
         "while [ \"$(systemctl --user show -P ActiveState kgirl-dual-nightly.service)\" = activating ]; do sleep 60; done; "
         f"systemctl --user start {LARGE}")
# The expert learns after the older nightly job, and only once the large model is back or staying off.
_LEARN = (f"while [ \"$(systemctl --user is-active {REST}.service)\" = active ] || "
          "[ \"$(systemctl --user show -P ActiveState kgirl-dual-nightly.service)\" = activating ]; do sleep 60; done; "
          "exec \"$0\" -m kgirl.dual expert night")
_SCREEN = ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "XDG_CURRENT_DESKTOP", "XDG_SESSION_TYPE", "XDG_RUNTIME_DIR",
           "DBUS_SESSION_BUS_ADDRESS", "PATH")
Run = Callable[..., subprocess.CompletedProcess]


def _run(argv, **kw):
    return subprocess.run(argv, capture_output=True, text=True, timeout=kw.pop("timeout", 30), check=False, **kw)


def _open_port(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _wait(ready: Callable[[], bool], seconds: float) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ready():
            return True
        time.sleep(0.3)
    return False


def active(part: str, run: Run = _run) -> bool:
    return run(["systemctl", "--user", "is-active", UNITS[part]]).stdout.strip() == "active"


def serve(part: str, argv: list[str], *, cwd: Path, env: dict[str, str] | None = None, restart: bool = True,
          run: Run = _run) -> str | None:
    """Start one part as a user service. Returns the reason if systemd refused."""
    unit = UNITS[part]
    run(["systemctl", "--user", "reset-failed", unit])
    cmd = ["systemd-run", "--user", f"--unit={unit}", "--collect", "--quiet", f"--working-directory={cwd}",
           f"--description=kgirl {part}"]
    if restart:
        cmd += ["--property=Restart=on-failure", "--property=RestartSec=3"]
    both = {k: os.environ[k] for k in _SCREEN if os.environ.get(k)} | (env or {})
    cmd += [f"--setenv={k}={v}" for k, v in both.items()]
    done = run([*cmd, "--", *argv])
    return None if done.returncode == 0 else (done.stderr or "systemd refused").strip().splitlines()[-1]


def start_large(run: Run = _run) -> str:
    """The most accurate local model, when it is installed. Without it the quick one answers."""
    if os.environ.get("KGIRL_LARGE", "1") == "0":
        return "ready without it (KGIRL_LARGE=0)"
    if not _open_port(LARGE_PORT):
        run(["ollama", "stop", "qwen2.5:7b"])
        if run(["systemctl", "--user", "start", LARGE]).returncode:
            return "ready without it. The quick model answers"
        remember(large=True)
    if run(["systemctl", "--user", "is-active", "kgirl-dual-nightly.timer"]).stdout.strip() == "active" and \
            run(["systemctl", "--user", "is-active", REST + ".timer"]).stdout.strip() != "active":
        run(["systemd-run", "--user", f"--unit={REST}", "--on-calendar=*-*-* 02:25:00", "--quiet", "--collect",
             "--description=Give the graphics card to training, then take it back", "sh", "-c", _REST])

    def healthy() -> bool:
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
                    f"http://127.0.0.1:{LARGE_PORT}/health", timeout=1) as r:
                return r.status == 200
        except OSError:
            return False
    return "ready" if _wait(healthy, 90) else "still loading. The quick model answers until then"


def expert():
    from ..dual.config import DualConfig
    from ..dual.expert import Expert
    return Expert(DualConfig())


def start_expert(run: Run = _run) -> str:
    """The small coding expert, on the processor beside the large model, and its nightly lesson."""
    e = expert()
    if not (e.q8.is_file() and Path(e.cfg.llama_server).is_file()):
        return "ready without it. To add it: kgirl-unified expert prepare"
    got = e.serve()
    if not got["ok"]:
        return f"couldn't start: {got['error']}"
    if run(["systemctl", "--user", "is-active", LEARN + ".timer"]).stdout.strip() != "active":
        run(["systemd-run", "--user", f"--unit={LEARN}", "--on-calendar=*-*-* 03:20:00", "--quiet", "--collect",
             "--description=Train kgirl's coding expert and test it", *[f"--setenv={k}={v}" for k, v in _env().items()],
             "sh", "-c", _LEARN, python()])
    return f"ready, answering with {got['active']}"


def voicebox_home() -> Path:
    return Path(os.environ.get("KGIRL_VOICEBOX") or Path.home() / "voicebox").expanduser()


def python() -> str:
    venv = Path(os.environ.get("KGIRL_VENV") or Path.home() / ".kgirl/venv").expanduser() / "bin/python3"
    return str(venv) if venv.exists() else sys.executable


def companion() -> Path | None:
    for base in (flot_home() / "ui", SOURCE.parent / "ui"):
        found = base / "comprehendor/second/second.py"
        if found.is_file():
            return found
    return None


def _env() -> dict[str, str]:
    from ..control.core import environment, ControlError
    keep = {"PYTHONPATH": str(SOURCE), "KGIRL_CODE": str(SOURCE.parent), "SECOND_KGIRL_CODE": str(SOURCE),
            "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        keep |= {k: v for k, v in environment().items() if k.startswith("KGIRL_") and k != "KGIRL_CODE"}
    except ControlError:
        pass
    return keep


# ------------------------------------------------------------------ the parts, in starting order

def start_models() -> str:
    return "ready" if _wait(lambda: _open_port(11434), 3) else \
        "off. Start Ollama with `sudo systemctl start ollama`, then try again"


def start_voice() -> str:
    if _open_port(VOICE_PORT):
        return "ready"
    home = voicebox_home()
    py = home / "backend/venv/bin/python"
    if not py.exists():
        return f"not installed in {home}. Run packaging/install/install-voice.sh"
    why = serve("voice", [str(py), "-m", "backend.main", "--host", "127.0.0.1", "--port", str(VOICE_PORT),
                          "--data-dir", str(home / "data")], cwd=home)
    if why:
        return f"couldn't start: {why}"
    if not _wait(lambda: _open_port(VOICE_PORT), 60):
        return f"still starting. Its log: journalctl --user -u {UNITS['voice']}"
    return "ready" if _warm_voice() else "on, but the first words may be slow"


def _warm_voice() -> bool:
    """Load the voice now, so the first answer isn't late. The sound is thrown away."""
    body = json.dumps({"model": "kokoro", "voice": "kokoro:af_heart", "input": "Ready.", "response_format": "wav"})
    req = urllib.request.Request(f"http://127.0.0.1:{VOICE_PORT}/v1/audio/speech", body.encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=90) as r:
            return r.read(4) == b"RIFF"
    except OSError:
        return False


def start_council() -> str:
    if _open_port(8091):
        return "ready"
    done = _run(["systemctl", "--user", "start", "kgirl-council"])
    return "ready" if done.returncode == 0 else "not installed here"


def daemon_source() -> str:
    """The folder the running coding service was started from, or an empty string."""
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            words = (proc / "cmdline").read_bytes().split(b"\0")
            if b"daemon" in words and b"serve" in words and b"kgirl.harness" in words:
                env = dict(e.split(b"=", 1) for e in (proc / "environ").read_bytes().split(b"\0") if b"=" in e)
                return env.get(b"PYTHONPATH", b"").decode().split(os.pathsep)[0]
        except (OSError, ValueError):
            continue
    return ""


def start_daemon() -> str:
    running = daemon_source()
    if running:
        same = Path(running).resolve() == SOURCE
        return "ready" if same else f"on, from an older copy ({running}). It was left running for your agents"
    exe = shutil.which("kgirl") or str(Path.home() / ".local/bin/kgirl")
    argv = [exe] if Path(exe).exists() else [python(), "-m", "kgirl.harness"]
    done = _run([*argv, "daemon", "start"], env={**os.environ, **_env()}, timeout=60)
    return "ready" if done.returncode == 0 else "couldn't start: " + (done.stderr or done.stdout).strip()[-200:]


def studio_port() -> int:
    """Our own port: the usual one, or the next if an older Studio already has it."""
    saved = read().get("studio")
    if saved and active("studio"):
        return int(saved)
    return next(p for p in range(STUDIO_PORT, STUDIO_PORT + 20) if not _open_port(p))


def start_studio(show: bool) -> str:
    port = studio_port()
    if not active("studio"):
        why = serve("studio", [python(), "-m", "kgirl.studio", "--port", str(port)], cwd=Path.home(), env=_env())
        if why:
            return f"couldn't start: {why}"
        remember(studio=port)
    from ..studio.server import running_app, window_command
    if not _wait(lambda: running_app(port) is not None, 30):
        return f"still starting. Its log: journalctl --user -u {UNITS['studio']}"
    if show:
        subprocess.Popen(window_command(f"http://127.0.0.1:{port}/", True), stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)
    return f"ready at http://127.0.0.1:{port}/"


def start_companion() -> str:
    found = companion()
    if found is None:
        return "not in this copy"
    if active("companion"):
        _run(["/usr/bin/python3", str(found)], env={**os.environ, **_env()})      # calls it over
        return "ready"
    why = serve("companion", ["/usr/bin/python3", str(found)], cwd=Path.home(), env=_env(), restart=False)
    return f"couldn't start: {why}" if why else "ready. Move your mouse, then touch the second cursor"


def up(show: bool = True, say: Callable[[str, str], None] = lambda part, how: None) -> dict[str, str]:
    report = {}
    for part, start in (("models", start_models), ("large model", start_large), ("expert", start_expert), ("voice", start_voice), ("council", start_council),
                        ("coding service", start_daemon), ("studio", lambda: start_studio(show)),
                        ("companion", start_companion)):
        try:
            report[part] = start()
        except Exception as exc:  # one broken part must not keep the others from starting
            report[part] = f"couldn't start: {exc}"
        say(part, report[part])
    try:
        from .models import overview
        overview()
    except Exception as exc:  # the written overview is a convenience
        report["model overview"] = f"couldn't write it: {exc}"
    return report


def down() -> dict[str, str]:
    """Stop only what `up` started. The coding service and the council stay, because your agents use them."""
    found = companion()
    if found and active("companion"):
        _run(["/usr/bin/python3", str(found), "--leave"])
    report = {}
    for part, unit in reversed(UNITS.items()):
        was = active(part)
        if was:
            _run(["systemctl", "--user", "stop", unit])
        report[part] = "stopped" if was else "was off"
    _run(["systemctl", "--user", "stop", REST + ".timer", REST + ".service", LEARN + ".timer"])
    if _run(["systemctl", "--user", "is-active", EXPERT]).stdout.strip() == "active":
        _run(["systemctl", "--user", "stop", EXPERT])
        report["expert"] = "stopped"
    if read().get("large"):
        _run(["systemctl", "--user", "stop", LARGE], timeout=60)
        remember(large=False)
        report["large model"] = "stopped"
    return report


def _tell(title: str, body: str, urgent: bool = False) -> None:
    if shutil.which("notify-send"):
        _run(["notify-send", "-a", "kgirl", "-u", "critical" if urgent else "normal", title, body])


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog=f"kgirl-unified {argv[0]}", description=__doc__.splitlines()[0])
    ap.add_argument("--no-open", action="store_true", help="don't open the Studio window")
    ap.add_argument("--notify", action="store_true", help="also show desktop messages, for the icon")
    args = ap.parse_args(argv[1:])
    if argv[0] == "down":
        for part, how in down().items():
            print(f"  {part:<15} {how}")
        return 0
    if args.notify:
        _tell("kgirl is starting", "The voice can take up to a minute the first time.")
    report = up(not args.no_open, lambda part, how: print(f"  {part:<15} {how}", flush=True))
    wrong = [f"{p}: {how}" for p, how in report.items() if not how.startswith("ready")]
    if args.notify:
        _tell("kgirl is ready", "\n".join(wrong) or "Everything is on. Move your mouse to find the second cursor.")
    return 1 if any("couldn't start" in w or ": off" in w for w in wrong) else 0
