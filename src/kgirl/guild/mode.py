from __future__ import annotations
from enum import Enum
import os
from pathlib import Path

class GuildMode(str, Enum):
    OFF = "off"
    RECORD = "record"
    ON = "on"

def current_mode(home: str | os.PathLike[str] | None = None) -> GuildMode:
    if os.environ.get("KGIRL_GUILD", "").strip().lower() == "off":
        return GuildMode.OFF
    raw = os.environ.get("KGIRL_GUILD")
    if raw is None:
        path = Path(home or os.environ.get("KGIRL_HOME", "~/.kgirl")).expanduser() / "guild" / "mode"
        try:
            raw = path.read_text(encoding="utf-8").strip()
        except OSError:
            raw = "off"
    try:
        return GuildMode(raw.strip().lower())
    except ValueError:
        return GuildMode.OFF
