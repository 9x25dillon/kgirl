"""Hash-pinned bridge to the trained tauls_qwen4 mesh (v1-mesh-s) and its council server.

The mesh checkpoint belongs to the separate Qwen4 ``tauls_qwen4`` lineage, not kgirl.tauls.
It is preserved read-only and served by council_v2 on :8091; Mind A evolves the kgirl-native
TA-ULS lineage separately (see mind_a.py). Source artifacts under Qwen4/runs are never mutated.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from kgirl.paths import QWEN4_ROOT

from .config import DualConfig
from .ledger import DualLedger

MESH_FILES = ("mesh_model.pt", "holo_memory.npz", "holo_memory.json", "manifest.json")
COUNCIL_ROOT = QWEN4_ROOT
COUNCIL_SERVER = COUNCIL_ROOT / "council_v2" / "server.py"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pin_mesh(cfg: DualConfig, ledger: DualLedger | None = None) -> dict[str, Any]:
    src = cfg.mesh_source
    manifest_path = src / "manifest.json"
    ckpt = src / "mesh_model.pt"
    if not manifest_path.is_file():
        return {"ok": False, "error": f"missing manifest at {manifest_path}"}
    if not ckpt.is_file():
        return {"ok": False, "error": f"missing checkpoint {ckpt}"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("checkpoint_sha256")
    actual = _sha256(ckpt)
    if expected and actual != expected:
        return {"ok": False, "error": "checkpoint sha256 does not match manifest", "expected": expected, "actual": actual}
    dest = cfg.mind_a_dir / "mesh"
    dest.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in MESH_FILES:
        s = src / name
        if s.is_file():
            shutil.copy2(s, dest / name)
            copied.append(name)
    entry = src.parent / "registry" / "versions" / "v1-mesh-s" / "entry.json"
    if entry.is_file():
        shutil.copy2(entry, dest / "entry.json")
        copied.append("entry.json")
    dest_sha = _sha256(dest / "mesh_model.pt")
    report = {
        "ok": dest_sha == actual,
        "sha256": actual,
        "manifest_verified": bool(expected) and actual == expected,
        "copy_verified": dest_sha == actual,
        "source": str(src),
        "dest": str(dest),
        "copied": copied,
    }
    if ledger is not None:
        ledger.record("mesh_pinned", report)
    return report


def council_health(port: int = 8091, *, timeout_s: float = 2.0) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout_s) as resp:  # noqa: S310 (localhost only)
            return {"ok": True, "health": json.loads(resp.read().decode("utf-8"))}
    except (OSError, ValueError, urllib.error.URLError) as exc:
        return {"ok": False, "error": str(exc)}


def start_council(
    cfg: DualConfig,
    ledger: DualLedger | None = None,
    *,
    python: str | Path = Path.home() / ".kgirl" / "venv" / "bin" / "python3",
    wait_s: float = 30.0,
) -> dict[str, Any]:
    health = council_health(cfg.council_port)
    if health["ok"]:
        return {"ok": True, "already_running": True, "health": health["health"]}
    ckpt = cfg.mind_a_dir / "mesh" / "mesh_model.pt"
    if not ckpt.is_file():
        return {"ok": False, "error": "pinned mesh missing; run 'kgirl-dual mesh pin' first"}
    state_dir = cfg.mind_a_dir / "mesh" / "council_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.mind_a_dir / "mesh" / "council.log"
    env = {**os.environ, "PYTHONPATH": str(COUNCIL_ROOT)}
    with log_path.open("ab") as log:
        proc = subprocess.Popen(
            [str(python), str(COUNCIL_SERVER), "--ckpt", str(ckpt), "--state-dir", str(state_dir),
             "--port", str(cfg.council_port)],
            cwd=str(COUNCIL_ROOT), env=env, stdout=log, stderr=log, start_new_session=True,
        )
    pid_path = cfg.mind_a_dir / "mesh" / "council.pid"
    pid_path.write_text(str(proc.pid), encoding="utf-8")
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return {"ok": False, "error": f"council exited early (code {proc.returncode}); see {log_path}", "pid": proc.pid}
        health = council_health(cfg.council_port)
        if health["ok"]:
            report = {"ok": True, "pid": proc.pid, "port": cfg.council_port, "health": health["health"]}
            if ledger is not None:
                ledger.record("council_started", {"pid": proc.pid, "port": cfg.council_port, "ckpt_sha256": _sha256(ckpt)})
            return report
        time.sleep(0.5)
    return {"ok": False, "error": f"council did not become healthy within {wait_s}s; see {log_path}", "pid": proc.pid}


def stop_council(cfg: DualConfig, ledger: DualLedger | None = None) -> dict[str, Any]:
    pid_path = cfg.mind_a_dir / "mesh" / "council.pid"
    if not pid_path.is_file():
        return {"ok": False, "error": "no council pidfile; service managed externally, not killing unknown process"}
    pid = int(pid_path.read_text(encoding="utf-8").strip())
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pid_path.unlink(missing_ok=True)
        return {"ok": True, "already_stopped": True, "pid": pid}
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            pid_path.unlink(missing_ok=True)
            if ledger is not None:
                ledger.record("council_stopped", {"pid": pid})
            return {"ok": True, "pid": pid}
        time.sleep(0.3)
    return {"ok": False, "error": f"council pid {pid} did not exit within 10s", "pid": pid}
