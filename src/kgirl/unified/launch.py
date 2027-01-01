"""Unified surface dispatcher for kgirl.unified (never invokes a shell or starts anything destructive)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import webbrowser
from collections.abc import Callable
from pathlib import Path

from .registry import collection_dir, flot_home, live_portal_path

Runner = Callable[[list[str]], int]


def _default_run(cmd: list[str]) -> int:
    env = None
    if cmd[:2] == [sys.executable, "-m"]:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(cmd, check=False, env=env).returncode


def resolve_target(target: str, extra: list[str] | None = None) -> list[str]:
    """Return the exact argv list to launch a kgirl surface without shell injection."""
    tail = list(extra or [])
    local_bin = Path.home() / ".local" / "bin"

    def find_bin(name: str) -> str:
        found = shutil.which(name)
        if found:
            return found
        cand = local_bin / name
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
        return name

    def surface(name: str, module: str, *args: str) -> list[str]:
        exe = find_bin(name)
        if exe == name:
            prefix = [sys.executable, "-m", module]
            if name == "kgirl-ui":
                prefix.append("ui")
            return [*prefix, *args]
        return [exe, *args]

    if target == "studio":
        return surface("kgirl-studio", "kgirl.studio", "--open", *tail)
    if target == "flotensuation":
        return surface("kgirl-flotensuation", "kgirl.flotensuation", *tail)
    if target == "tui":
        return surface("kgirl-ui", "kgirl.harness", *tail)
    if target == "doctor":
        return surface("kgirl", "kgirl.harness", "doctor", *tail)
    if target == "dual":
        return surface("kgirl-dual", "kgirl.dual", *(tail or ["status"]))
    if target == "pocket":
        return [find_bin("kgirl-pocket"), *(tail or ["status"])]
    if target == "watch":
        return [find_bin("kgirl-watch"), *(tail or ["log"])]
    if target == "vault":
        return [find_bin("kgirl-vault"), *(tail or ["status"])]
    if target == "second":
        sec = flot_home() / "ui" / "comprehendor" / "second" / "second.py"
        if not sec.is_file():
            raise FileNotFoundError(f"local-only desktop companion not found at {sec}")
        return ["python3", str(sec), *tail]
    raise ValueError(f"unknown target: {target!r}")


def open_portal(path: Path | None = None, *, dry_run: bool = False) -> Path:
    html = path or live_portal_path()
    if path is None and not html.is_file():
        html = collection_dir() / "presentation" / "index.html"
    html = html.absolute()
    if not html.is_file():
        raise FileNotFoundError(
            f"presentation portal not found at {html} — run `kgirl-unified portal` first"
        )
    if not dry_run:
        webbrowser.open(html.as_uri())
    return html


def launch(
    target: str, extra: list[str] | None = None, *, runner: Runner = _default_run
) -> int:
    from ..access_rules import command_denial
    argv = resolve_target(target, extra)
    denial = command_denial(argv, Path.cwd())
    if denial:
        raise PermissionError(denial)
    return int(runner(argv))
