"""Read-only edge hardware status for Nexus and doctor.

No adb, SSH, mount, or network operations are performed. The inspector only reads
local link markers, the pocket status JSON, and the mounted vault fallback.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import json, os, time
from pathlib import Path

@dataclass(frozen=True)
class HardwareStatus:
    router: dict
    pocket: dict
    vault: dict

def _age(path: Path) -> float | None:
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return None

def _router(home: Path) -> dict:
    carrier = Path("/sys/class/net/enp3s0/carrier")
    chunks = home / "chunks" / "all"
    db = chunks / "all-repos.db"
    marker = chunks / "router-synced"
    try:
        link = carrier.read_text().strip() == "1"
    except OSError:
        link = False
    return {
        "interface": "enp3s0",
        "carrier": link,
        "router_ssh_configured": bool(os.environ.get("KGIRL_ROUTER_SSH")),
        "index_present": db.is_file(),
        "router_synced": marker.is_file() and db.is_file() and marker.stat().st_mtime >= db.stat().st_mtime,
        "sync_age_s": _age(marker),
    }

def _pocket(home: Path) -> dict:
    path = home / "pocket.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("pocket status must be an object")
    except (OSError, ValueError, json.JSONDecodeError):
        return {"present": False, "up": False, "reason": "unavailable"}
    return {
        "present": True,
        "up": bool(data.get("up")),
        "model": data.get("model"),
        "endpoint": data.get("endpoint") or data.get("url"),
        "last_ok_age_s": _age(path),
    }

def _vault(media_root: Path | None = None, primary_root: Path | None = None) -> dict:
    candidates = [primary_root or Path("/mnt/kgirl-vault")]
    media = media_root or (Path("/run/media") / os.environ.get("USER", ""))
    if media.is_dir():
        candidates.extend(sorted(media.glob("*/@kgirl-vault")))
    for root in candidates:
        if root.is_dir():
            snapshots = root / ".snapshots"
            return {"mounted": True, "path": str(root), "snapshots": snapshots.is_dir(),
                    "fallback": root != candidates[0]}
    return {"mounted": False, "path": None, "snapshots": False, "fallback": False}

def inspect_edge_hardware(home: str | os.PathLike[str] | None = None,
                          media_root: str | os.PathLike[str] | None = None,
                          vault_root: str | os.PathLike[str] | None = None) -> dict:
    root = Path(home or os.environ.get("KGIRL_HOME", "~/.kgirl")).expanduser()
    fallback_root = Path(media_root).expanduser() if media_root is not None else None
    primary_root = Path(vault_root).expanduser() if vault_root is not None else None
    result = HardwareStatus(_router(root), _pocket(root), _vault(fallback_root, primary_root))
    return asdict(result)
