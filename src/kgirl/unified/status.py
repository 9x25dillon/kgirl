"""Read-only live status aggregator for kgirl.unified (never starts, stops, or writes anything)."""

from __future__ import annotations

import json
import os
import shutil
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import __version__
from .registry import (
    COMPONENTS,
    BackupTarget,
    collection_dir,
    flot_home,
    kgirl_home,
    load_backup_targets,
)
from .verification import verify_collection

PortProbe = Callable[[str, int, float], bool]


def tcp_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def unix_open(sock_path: Path, timeout: float = 0.25) -> bool:
    if not sock_path.exists():
        return False
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(str(sock_path))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def disk_usage_info(path: Path) -> dict[str, Any]:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    if not probe.exists():
        return {"exists": False, "path": str(path)}
    try:
        usage = shutil.disk_usage(probe)
        return {
            "exists": path.exists(),
            "mounted_probe": str(probe),
            "path": str(path),
            "total_gib": round(usage.total / (1024**3), 1),
            "used_gib": round(usage.used / (1024**3), 1),
            "free_gib": round(usage.free / (1024**3), 1),
            "has_manifest": (path / "MANIFEST.json").is_file(),
            "has_checksums": (path / "SHA256SUMS").is_file(),
        }
    except OSError as exc:
        return {"exists": False, "path": str(path), "error": str(exc)}


def _read_manifest(col: Path) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    mpath = col / "MANIFEST.json"
    if not mpath.is_file():
        return None, {"present": False}
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        return data, {
            "present": True,
            "created": data.get("created"),
            "items": len(data.get("items") or []),
            "sources_reviewed": len(data.get("reviewed_sources") or []),
            "worktrees": len(data.get("worktrees") or []),
        }
    except (OSError, ValueError) as exc:
        return None, {"present": True, "error": str(exc)}


def collect_status(
    *,
    home: Path | None = None,
    flot: Path | None = None,
    collection: Path | None = None,
    backup_targets: tuple[BackupTarget, ...] | None = None,
    port_probe: PortProbe = tcp_open,
    sock_probe: Callable[[Path], bool] = unix_open,
) -> dict[str, Any]:
    kh = home or kgirl_home()
    fh = flot or flot_home()
    col = collection or collection_dir()

    manifest_data, manifest_summary = _read_manifest(col)
    targets = (
        backup_targets
        if backup_targets is not None
        else load_backup_targets(manifest_data)
    )

    services: dict[str, dict[str, Any]] = {}
    sock_path = kh / "agent.sock"
    services["daemon"] = {"up": bool(sock_probe(sock_path)), "endpoint": str(sock_path)}
    for comp in COMPONENTS:
        if comp.port is not None:
            services[comp.id] = {
                "up": bool(port_probe("127.0.0.1", comp.port, 0.25)),
                "endpoint": f"http://127.0.0.1:{comp.port}",
                "name": comp.name,
            }

    binaries = {
        name: shutil.which(name) or ""
        for name in (
            "kgirl",
            "kgirl-unified",
            "kgirl-studio",
            "kgirl-flotensuation",
            "kgirl-dual",
            "kgirl-ui",
            "kgirl-pocket",
            "kgirl-watch",
            "kgirl-vault",
            "ollama",
        )
    }

    dual_ledger = "absent"
    ledger_db = kh / "dual" / "ledger.db"
    if ledger_db.is_file():
        dual_ledger = f"present ({ledger_db.stat().st_size} bytes)"

    backups = {
        t.id: {
            "label": t.label,
            "device_hint": t.device_hint,
            **disk_usage_info(t.path),
            "verification": verify_collection(t.path),
        }
        for t in targets
    }

    return {
        "version": __version__,
        "kgirl_home": str(kh),
        "flot_home": str(fh),
        "collection_dir": str(col),
        "services": services,
        "services_up": sum(1 for v in services.values() if v.get("up")),
        "services_total": len(services),
        "binaries": binaries,
        "manifest": manifest_summary,
        "dual_ledger": dual_ledger,
        "backups": backups,
        "components_total": len(COMPONENTS),
        "env_overrides": {
            k: os.environ[k]
            for k in ("KGIRL_HOME", "KGIRL_CODE", "KGIRL_LOCAL_ONLY", "KGIRL_MIND_CTX")
            if k in os.environ
        },
    }


def format_status_text(snap: dict[str, Any]) -> str:
    lines = [
        f"kgirl-unified v{snap['version']}  ({snap['components_total']} registered components)",
        f"  KGIRL_HOME:  {snap['kgirl_home']}",
        f"  FLOT_HOME:   {snap['flot_home']}",
        f"  COLLECTION:  {snap['collection_dir']}",
        "",
        f"Services ({snap['services_up']}/{snap['services_total']} up):",
    ]
    for sid, info in snap["services"].items():
        mark = "UP  " if info.get("up") else "down"
        lines.append(f"  [{mark}] {sid:<10s} {info.get('endpoint', '')}")
    lines.append("")
    lines.append("Launchers:")
    for name, loc in snap["binaries"].items():
        lines.append(f"  {name:<22s} {loc or '(not on PATH)'}")
    lines.append("")
    man = snap["manifest"]
    if man.get("present"):
        lines.append(
            f"Collection manifest: {man.get('items', '?')} entries, "
            f"{man.get('sources_reviewed', '?')} sources reviewed (created {man.get('created', '?')})"
        )
    else:
        lines.append("Collection manifest: not found")
    lines.append(f"Dual ledger: {snap['dual_ledger']}")
    lines.append("")
    lines.append("Backup drives:")
    for bid, info in snap["backups"].items():
        state = info.get("verification", "UNCHECKED")
        free = f"{info['free_gib']} GiB free" if "free_gib" in info else "unavailable"
        dev = f" ({info['device_hint']})" if info.get("device_hint") else ""
        lines.append(f"  [{state:<7s}] {bid:<4s} {info['label']}{dev} — {free}")
    return "\n".join(lines)
