"""The few things kgirl's starter and voice remember between runs."""

from __future__ import annotations

import json
import os
from pathlib import Path


def state_dir() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state") / "kgirl"


def read() -> dict:
    try:
        return json.loads((state_dir() / "everything.json").read_text())
    except (OSError, ValueError):
        return {}


def remember(**what) -> None:
    state_dir().mkdir(parents=True, exist_ok=True)
    (state_dir() / "everything.json").write_text(json.dumps(read() | what) + "\n")
