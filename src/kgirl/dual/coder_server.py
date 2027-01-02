"""LoRA coder server: llama-server on :8093 with the converted 1.5B base + adapter bank.

Hotswap is a live /lora-adapters scale change (KV cache preserved), driven inside the
adapter bank's drain_and_swap. Scale 0 is the sealed base; scale 1 applies the adapter.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from kgirl.harness.llm.openai_backend import OpenAICompatBackend

from .config import DualConfig
from .ledger import DualLedger
from .lora_train import BASE_GGUF_NAME

CODER_ALIAS = "qwen2.5-coder-lora"


class CoderServer:
    def __init__(self, cfg: DualConfig, ledger: DualLedger | None = None):
        self.cfg = cfg
        self.ledger = ledger
        self.dir = cfg.home / "coder"
        self.pid_path = self.dir / "coder.pid"
        self.log_path = self.dir / "coder.log"
        self.base_gguf = cfg.adapters_dir / "gguf" / BASE_GGUF_NAME

    def command(self, *, lora: Path | None = None) -> list[str]:
        cmd = [
            str(self.cfg.llama_server),
            "--model", str(self.base_gguf),
            "--host", "127.0.0.1",
            "--port", str(self.cfg.coder_port),
            "-ngl", "99",
            "--ctx-size", "8192",
            "--flash-attn", "on",
            "--cache-type-k", "q8_0",
            "--cache-type-v", "q8_0",
            "--threads", "8",
            "--alias", CODER_ALIAS,
        ]
        if lora is not None:
            cmd += ["--lora", str(lora)]
        return cmd

    def health(self, *, timeout_s: float = 2.0) -> dict[str, Any]:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.cfg.coder_port}/health", timeout=timeout_s) as resp:  # noqa: S310 (localhost only)
                return {"ok": resp.status == 200, "status": resp.status}
        except urllib.error.HTTPError as exc:
            return {"ok": False, "status": exc.code}
        except (OSError, ValueError, urllib.error.URLError) as exc:
            return {"ok": False, "error": str(exc)}

    def start(self, *, lora: Path | None = None, wait_s: float = 120.0) -> dict[str, Any]:
        if self.health()["ok"]:
            return {"ok": True, "already_running": True, "port": self.cfg.coder_port}
        if not self.base_gguf.is_file():
            return {"ok": False, "error": f"base GGUF missing: {self.base_gguf}; run convert_base first"}
        self.dir.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("ab") as log:
            proc = subprocess.Popen(self.command(lora=lora), stdout=log, stderr=log, start_new_session=True)
        self.pid_path.write_text(str(proc.pid), encoding="utf-8")
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return {"ok": False, "error": f"llama-server exited early (code {proc.returncode}); see {self.log_path}",
                        "pid": proc.pid}
            if self.health()["ok"]:
                report = {"ok": True, "pid": proc.pid, "port": self.cfg.coder_port, "lora": str(lora) if lora else None}
                if self.ledger is not None:
                    self.ledger.record("coder_started", {"pid": proc.pid, "port": self.cfg.coder_port})
                return report
            time.sleep(0.5)
        return {"ok": False, "error": f"coder not healthy within {wait_s}s; see {self.log_path}", "pid": proc.pid}

    def stop(self) -> dict[str, Any]:
        if not self.pid_path.is_file():
            return {"ok": False, "error": "no coder pidfile; server managed externally, not killing unknown process"}
        pid = int(self.pid_path.read_text(encoding="utf-8").strip())
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            self.pid_path.unlink(missing_ok=True)
            return {"ok": True, "already_stopped": True, "pid": pid}
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                self.pid_path.unlink(missing_ok=True)
                if self.ledger is not None:
                    self.ledger.record("coder_stopped", {"pid": pid})
                return {"ok": True, "pid": pid}
            time.sleep(0.5)
        return {"ok": False, "error": f"coder pid {pid} did not exit within 60s", "pid": pid}

    def set_lora_scale(self, scale: float) -> dict[str, Any]:
        payload = json.dumps([{"id": 0, "scale": float(scale)}]).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.cfg.coder_port}/lora-adapters", data=payload,
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:  # noqa: S310 (localhost only)
                return {"ok": resp.status == 200, "scale": scale}
        except (OSError, ValueError, urllib.error.URLError) as exc:
            return {"ok": False, "error": str(exc), "scale": scale}

    def backend(self) -> OpenAICompatBackend:
        return OpenAICompatBackend(
            f"http://127.0.0.1:{self.cfg.coder_port}", model=CODER_ALIAS, name="coder-lora", timeout_s=300.0
        )
