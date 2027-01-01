"""LoRA coder-lane training orchestration: VRAM gate, qlora-venv subprocess, GGUF conversion."""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from kgirl.fboy import local_runtime as lr
from kgirl.paths import QWEN4_ROOT

from . import vram
from .config import DualConfig
from .judge import health as judge_health
from .ledger import DualLedger

QLORA_PY = QWEN4_ROOT / ".venv_qlora/bin/python"
LLAMA_CPP = QWEN4_ROOT / "llama.cpp"
REPO_ROOT = Path(__file__).resolve().parents[3]
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "dual" / "train_lora.py"
BASE_GGUF_NAME = "qwen2.5-coder-1.5b-f16.gguf"


def vram_gate(cfg: DualConfig, *, min_free_mib: float = 6800.0,
              snap: dict[str, Any] | None = None) -> dict[str, Any]:
    if judge_health(cfg)["ok"]:
        return {"ok": False, "reason": "judge server running; stop it before LoRA training"}
    snap = snap if snap is not None else vram.snapshot()
    gpu = snap.get("gpu") or {}
    if not gpu.get("ok"):
        return {"ok": False, "reason": f"GPU probe failed: {gpu.get('error')}"}
    if float(gpu.get("temp_c", 0.0)) >= cfg.thermal_alert_c:
        return {"ok": False, "reason": f"thermal alert: {gpu.get('temp_c')} C"}
    free = float(gpu.get("vram_free_mib", 0.0))
    if free < min_free_mib:
        return {"ok": False, "reason": f"only {free} MiB VRAM free; LoRA recipe needs >= {min_free_mib} MiB"}
    return {"ok": True, "vram_free_mib": free}


def evict_ollama(cfg: DualConfig) -> list[str]:
    probe = lr.probe_ollama(base_url=cfg.ollama_base_url)
    evicted: list[str] = []
    for m in probe.get("loaded") or ():
        payload = json.dumps({"model": m["name"], "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            f"{cfg.ollama_base_url.rstrip('/')}/api/generate", data=payload,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0):  # noqa: S310 (localhost only)
                evicted.append(m["name"])
        except (OSError, urllib.error.URLError):
            continue
    return evicted


def build_train_cmd(cfg: DualConfig, data_path: Path, out: Path, *, steps: int, seed: float,
                    bs: int = 2, accum: int = 4, seq: int = 256, fp32: bool = False) -> list[str]:
    cmd = [
        str(QLORA_PY), str(TRAIN_SCRIPT),
        "--base-dir", str(cfg.coder_base_dir),
        "--data", str(data_path),
        "--out", str(out),
        "--steps", str(steps),
        "--seed-float", str(seed),
        "--bs", str(bs),
        "--accum", str(accum),
        "--seq", str(seq),
    ]
    if fp32:
        cmd.append("--fp32")
    return cmd


def train(cfg: DualConfig, data_path: str | Path, *, ledger: DualLedger | None = None,
          steps: int = 200, seed: float = 0.4123, out_name: str | None = None,
          min_free_mib: float = 6800.0, evict: bool = True,
          bs: int = 2, accum: int = 4, seq: int = 256, fp32: bool = False) -> dict[str, Any]:
    gate = vram_gate(cfg, min_free_mib=min_free_mib)
    if not gate["ok"]:
        return gate
    if evict:
        evict_ollama(cfg)
        gate = vram_gate(cfg, min_free_mib=min_free_mib)
        if not gate["ok"]:
            return gate
    out = cfg.adapters_dir / (out_name or f"lora-{int(time.time())}")
    cmd = build_train_cmd(cfg, Path(data_path), out, steps=steps, seed=seed, bs=bs, accum=accum, seq=seq, fp32=fp32)
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    log_path = out.with_suffix(".log")
    out.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=log, timeout=3600)
    report_path = out / "train_report.json"
    if proc.returncode != 0 or not report_path.is_file():
        return {"ok": False, "error": f"training failed (code {proc.returncode}); see {log_path}", "out": str(out)}
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["out"] = str(out)
    if ledger is not None:
        ledger.record("lora_trained", {k: report.get(k) for k in
                                       ("steps", "seed_float", "adapter_dir", "target_layers", "base_sha_verified", "last_loss")})
    return report


def convert_base(cfg: DualConfig, *, outtype: str = "f16") -> dict[str, Any]:
    out = cfg.adapters_dir / "gguf" / BASE_GGUF_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(QLORA_PY), str(LLAMA_CPP / "convert_hf_to_gguf.py"), str(cfg.coder_base_dir),
           "--outfile", str(out), "--outtype", outtype]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0 or not out.is_file():
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-2000:]}
    return {"ok": True, "gguf": str(out), "bytes": out.stat().st_size}


def convert_adapter(cfg: DualConfig, adapter_dir: str | Path, *, outtype: str = "f16") -> dict[str, Any]:
    adapter_dir = Path(adapter_dir)
    out = adapter_dir / "lora.gguf"
    cmd = [str(QLORA_PY), str(LLAMA_CPP / "convert_lora_to_gguf.py"), str(adapter_dir),
           "--base", str(cfg.coder_base_dir), "--outfile", str(out), "--outtype", outtype]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0 or not out.is_file():
        return {"ok": False, "error": (proc.stderr or proc.stdout)[-2000:]}
    return {"ok": True, "gguf": str(out), "bytes": out.stat().st_size}
