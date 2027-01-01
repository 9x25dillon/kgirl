from __future__ import annotations
from pathlib import Path

from .contracts import incumbent_fallback


def verify_tombstone_head(home: str | Path, expected_head: str) -> bool:
    path = Path(home).expanduser() / "guild" / "tombstones.head"
    try:
        return path.read_text(encoding="utf-8").strip() == str(expected_head)
    except (OSError, UnicodeError):
        return False


def resolve_tombstone_head(home: str | Path, expected_head: str) -> dict:
    if not verify_tombstone_head(home, expected_head):
        return incumbent_fallback("tombstone_head_mismatch")
    return {"incumbent": "kgirl-agent-b0", "abstain": False, "reason": "tombstone_head_verified"}
