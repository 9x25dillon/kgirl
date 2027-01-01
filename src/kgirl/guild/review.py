from __future__ import annotations
import os
from pathlib import Path


_AGENT_MARKERS = ("kgirl", "claude", "codex", "qwen", "agy", "agent")


def review_allowed(*, is_tty: bool, ancestry: list[str] | tuple[str, ...]) -> bool:
    if not is_tty:
        return False
    return not any(
        any(marker in str(command).lower() for marker in _AGENT_MARKERS)
        for command in ancestry
    )


def process_ancestry(pid: int | None = None) -> list[str]:
    current = os.getpid() if pid is None else int(pid)
    commands: list[str] = []
    seen: set[int] = set()
    while current > 1 and current not in seen:
        seen.add(current)
        try:
            stat = Path(f"/proc/{current}/stat").read_text(encoding="utf-8")
            parts = stat.rsplit(")", 1)[-1].split()
            parent = int(parts[1])
            command = Path(f"/proc/{current}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (OSError, ValueError, IndexError):
            break
        commands.append(command)
        current = parent
    return commands
