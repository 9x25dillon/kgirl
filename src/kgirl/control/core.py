"""Settings, services and modules behind `python -m kgirl.control`.

Settings are saved in one JSON file and passed as environment variables to whatever `run` or `start` launches
directly. A variable already set in the shell wins. Nothing here edits an agent's settings or a systemd unit.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
SWITCH = {"on": "1", "off": "0"}


class ControlError(ValueError):
    """Unknown name, bad value, or something this machine does not have."""


@dataclass(frozen=True)
class Setting:
    env: str
    default: str
    about: str
    values: dict[str, str] | None = None          # user word -> variable value; None means a model name
    risky: dict[str, str] | None = None           # user word -> what the user is agreeing to


SETTINGS: dict[str, Setting] = {
    "local-only": Setting("KGIRL_LOCAL_ONLY", "off", "Use only models on this computer", SWITCH,
                          {"off": "kgirl may send prompts to cloud models you have set up"}),
    "cloud-code": Setting("KGIRL_ALLOW_CLOUD_CODE", "off", "Let a cloud model write code", SWITCH,
                          {"on": "your code may be sent to a cloud provider"}),
    "cloud-chat": Setting("KGIRL_CHAT_CLOUD", "off", "Let a cloud model answer chats", SWITCH,
                          {"on": "your chats may be sent to a cloud provider"}),
    "desktop": Setting("KGIRL_NO_DESKTOP", "on", "Let chat open apps and control media", {"on": "0", "off": "1"},
                       {"on": "kgirl can open apps and run commands you approve"}),
    "sandbox": Setting("KGIRL_SANDBOX", "auto", "Isolation for code kgirl writes",
                       {k: k for k in ("auto", "bwrap", "netns", "off")},
                       {"off": "code written by a model runs without isolation",
                        "netns": "code written by a model can read your files"}),
    "agent": Setting("KGIRL_MCP_AGENT", "off", "Let other agents give kgirl coding tasks", SWITCH,
                     {"on": "connected agents can start coding tasks"}),
    "agent-apply": Setting("KGIRL_MCP_APPLY", "off", "Let those tasks change your files", SWITCH,
                           {"on": "connected agents can change files through kgirl"}),
    "agent-build": Setting("KGIRL_MCP_BUILD", "off", "Let other agents build new modules", SWITCH,
                           {"on": "connected agents can have kgirl write and run new code"}),
    "strict-claims": Setting("KGIRL_PORTER_FAIL_CLOSED", "off", "Refuse edits when file claims cannot be checked", SWITCH),
    "metabolism": Setting("KGIRL_LIFE", "on", "Adjust effort to kgirl's recent results", SWITCH),
    "code-model": Setting("KGIRL_SMITH_MODEL", "qwen2.5-coder:7b", "Ollama model that edits code"),
    "build-model": Setting("KGIRL_BUILD_MODEL", "same as code-model", "Ollama model that writes new modules"),
    "chat-model": Setting("KGIRL_CHAT_MODEL", "same as build-model", "Ollama model for chat"),
    "quick-model": Setting("KGIRL_JEV_MODEL", "qwen2.5-coder:1.5b", "Ollama model for quick decisions"),
}

# name -> (systemd user unit, or None for the daemon; what it does)
SERVICES: dict[str, tuple[str | None, str]] = {
    "daemon": (None, "Shared coding service used by your agents"),
    "council": ("kgirl-council.service", "Experimental model router"),
    "lanchat": ("kgirl-lanchat.service", "Chat from your phone over Wi-Fi"),
    "lanchat-tunnel": ("kgirl-lanchat-tunnel.service", "Link between the router and Wi-Fi chat"),
    "judge": ("kgirl-qwen4.service", "The large 35B model. Slower and more accurate. Needs the whole graphics card"),
    "watch": ("kgirl-watch.service", "Pop-ups that explain failures"),
    "nightly": ("kgirl-dual-nightly.timer", "Nightly training run"),
    "backup": ("kgirl-vault.timer", "Daily backup"),
}

Run = Callable[..., subprocess.CompletedProcess]


# ---------------------------------------------------------------- settings

def settings_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser()
    return base / "kgirl" / "control.json"


def _setting(name: str) -> Setting:
    if name not in SETTINGS:
        raise ControlError(f"unknown setting {name!r}; choose from {', '.join(SETTINGS)}")
    return SETTINGS[name]


def check_value(name: str, value: str) -> str:
    s = _setting(name)
    if s.values is not None and value not in s.values:
        raise ControlError(f"{name} must be one of {', '.join(s.values)}")
    if s.values is None and not re.fullmatch(r"[A-Za-z0-9][\w./:-]{0,199}", value):
        raise ControlError(f"{value!r} is not a model name")
    return value


def load() -> dict[str, str]:
    """Saved settings. A damaged file is an error, so a privacy choice is never dropped silently."""
    path = settings_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ControlError(f"cannot read {path}: {exc}") from None
    if not isinstance(data, dict):
        raise ControlError(f"{path} does not hold a list of settings")
    return {name: check_value(name, str(value)) for name, value in data.items()}


def save(name: str, value: str | None) -> None:
    """Store one setting, or go back to its default with None."""
    _setting(name)
    data = load()
    if value is None:
        data.pop(name, None)
    else:
        data[name] = check_value(name, value)
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
    os.replace(tmp, path)


def environment() -> dict[str, str]:
    """The environment for a launch: this shell's, plus saved settings it does not already set."""
    env = dict(os.environ)
    for name, value in load().items():
        s = SETTINGS[name]
        env.setdefault(s.env, s.values[value] if s.values else value)
    return env


def describe() -> list[tuple[str, str, str, str]]:
    """(name, value in effect, where it comes from, what it does) for every setting."""
    saved, rows = load(), []
    for name, s in SETTINGS.items():
        if s.env in os.environ:
            raw = os.environ[s.env]
            words = {v: k for k, v in (s.values or {}).items()}
            rows.append((name, words.get(raw, raw), f"set by {s.env}", s.about))
        else:
            rows.append((name, saved.get(name, s.default), "saved" if name in saved else "default", s.about))
    return rows


# ---------------------------------------------------------------- modules

def modules() -> dict[str, str]:
    """Every runnable kgirl module and its one-line description, found on disk so new ones appear by themselves."""
    import ast
    found = {}
    for main in sorted([*PACKAGE.glob("*/__main__.py"), *PACKAGE.glob("*/*/__main__.py")]):
        name = ".".join(main.parent.relative_to(PACKAGE).parts)
        about = ""
        for source in (main.with_name("__init__.py"), main):
            if source.is_file() and not about:
                try:
                    about = ast.get_docstring(ast.parse(source.read_text(encoding="utf-8"))) or ""
                except (OSError, SyntaxError, ValueError):
                    pass
        found[name] = about.strip().splitlines()[0] if about.strip() else ""
    return found


def module_command(name: str, args: list[str]) -> tuple[list[str], dict[str, str]]:
    if name not in modules():
        raise ControlError(f"unknown module {name!r}; run `modules` to see them")
    from ..access_rules import command_denial
    denial = command_denial(args, Path.cwd())
    if denial:
        raise ControlError(denial)
    env = environment()
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(PACKAGE.parent), env.get("PYTHONPATH", "")) if p)
    return [sys.executable, "-m", f"kgirl.{name}", *args], env


def run_module(name: str, args: list[str], run: Run = subprocess.run) -> int:
    command, env = module_command(name, args)
    return run(command, env=env).returncode


# ---------------------------------------------------------------- services

def _daemon(action: str, run: Run, **kwargs) -> subprocess.CompletedProcess:
    """Prefer the installed `kgirl`, so this copy never replaces the version your agents already use."""
    exe = shutil.which("kgirl")
    if exe:
        return run([exe, "daemon", action], env=environment(), **kwargs)
    command, env = module_command("harness", ["daemon", action])
    return run(command, env=env, **kwargs)


def service_state(name: str, run: Run = subprocess.run) -> str:
    """"running", "scheduled" (timers), "stopped", "failed", "not installed" or "unknown"."""
    unit = SERVICES[name][0]
    try:
        if unit is None:
            done = _daemon("status", run, capture_output=True, text=True, timeout=20)
            return "running" if done.returncode == 0 and done.stdout.startswith("running") else "stopped"
        done = run(["systemctl", "--user", "show", unit, "--property=LoadState,ActiveState"],
                   capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    found = dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
    if found.get("LoadState") == "not-found":
        return "not installed"
    on = "scheduled" if unit.endswith(".timer") else "running"
    return {"active": on, "activating": "running", "inactive": "stopped",
            "failed": "failed"}.get(found.get("ActiveState", ""), "unknown")


def switch_service(name: str, action: str, run: Run = subprocess.run) -> str:
    """Start or stop a service and return the state it ends up in. Login-time settings are left alone."""
    if name not in SERVICES:
        raise ControlError(f"unknown service {name!r}; choose from {', '.join(SERVICES)}")
    if action not in ("start", "stop"):
        raise ControlError("action must be start or stop")
    if service_state(name, run) == "not installed":
        raise ControlError(f"{name} is not installed on this computer")
    unit = SERVICES[name][0]
    try:
        if unit is None:
            done = _daemon(action, run, capture_output=True, text=True, timeout=60)
        else:
            done = run(["systemctl", "--user", action, unit], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ControlError(f"could not {action} {name}: {exc}") from None
    if done.returncode:
        raise ControlError(f"could not {action} {name}: {(done.stderr or done.stdout).strip()}")
    return service_state(name, run)
