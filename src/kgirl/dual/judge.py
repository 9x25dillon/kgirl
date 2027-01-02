"""On-demand Qwen4-35B-A3B judge lane (llama-server, soak-cleared Vulkan winner profile).

The GPU profile is the measured winner ``np1_dist_15_23_39_mtp`` from
Qwen4/INFERENCE_OPTIMIZATION.md: 30.1 tok/s decode, 45.9 tok/s prompt, 10/10 quality,
7227 MB VRAM, 2 h soak clean. It runs only while a gate/judge phase needs it, then stops
so Ollama keeps the card. CPU fallback (-ngl 0) serves when VRAM is busy.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from kgirl.harness.llm.base import BackendError
from kgirl.harness.llm.openai_backend import OpenAICompatBackend
from kgirl.paths import QWEN4_ROOT

from . import vram
from .config import DualConfig
from .ledger import DualLedger

OT_REGEX = r"per_layer_token_embd=CPU,token_embd=CPU,blk\.([0-9]|1[0-4]|1[6-9]|2[0-2]|2[4-9]|3[0-8])\.ffn_.*_exps=CPU"
SHARD_1 = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
SHARD_2 = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
MTP_DRAFT = QWEN4_ROOT / "models/qwen4-gguf/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf"
JUDGE_ALIAS = "qwen4-judge"
JUDGE_SYSTEM_EXPERT = (
    "You judge whether a newly trained adapter should be offered for use in a local coding model. The evidence is JSON from a "
    "paired exam on held-out questions: success before and after, the p value, the checks, and the change per question family. "
    "Start your answer with exactly ACCEPT or REJECT, then give one short sentence. ACCEPT only if it is clearly better overall, "
    "no family got worse, and nothing in the evidence looks inconsistent."
)


def judge_command(cfg: DualConfig, *, profile: str = "gpu", port: int | None = None) -> list[str]:
    if profile not in ("gpu", "cpu"):
        raise ValueError(f"unknown judge profile {profile!r}")
    model_dir = cfg.judge_model_dir
    cmd = [
        str(cfg.llama_server),
        "--model", str(model_dir / SHARD_1),
        "--ple", str(model_dir / SHARD_2),
        "-np", "1",
        "--load-mode", "mmap",
        "--ctx-size", "16384",
        "--flash-attn", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--host", "127.0.0.1",
        "--port", str(port if port is not None else cfg.judge_port),
        "--threads", "8",
        "--alias", JUDGE_ALIAS,
    ]
    if profile == "gpu":
        cmd += [
            "-ngl", "99", "-ncmoe", "0",
            "-ot", OT_REGEX,
            "--spec-type", "draft-mtp",
            "--spec-draft-model", str(MTP_DRAFT),
            "--spec-draft-n-max", "3",
            "--spec-draft-ngl", "99",
        ]
    else:
        cmd += ["-ngl", "0"]
    return cmd


def health(cfg: DualConfig, *, timeout_s: float = 2.0) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{cfg.judge_port}/health", timeout=timeout_s) as resp:  # noqa: S310 (localhost only)
            return {"ok": resp.status == 200, "status": resp.status}
    except urllib.error.HTTPError as exc:
        return {"ok": False, "status": exc.code}
    except (OSError, ValueError, urllib.error.URLError) as exc:
        return {"ok": False, "error": str(exc)}


class JudgeServer:
    def __init__(self, cfg: DualConfig, ledger: DualLedger | None = None):
        self.cfg = cfg
        self.ledger = ledger
        self.dir = cfg.home / "judge"
        self.pid_path = self.dir / "judge.pid"
        self.log_path = self.dir / "judge.log"

    def start(self, *, profile: str = "auto", wait_s: float = 240.0,
              snap: dict[str, Any] | None = None) -> dict[str, Any]:
        if health(self.cfg)["ok"]:
            return {"ok": True, "already_running": True, "port": self.cfg.judge_port}
        if profile == "auto":
            snap = snap if snap is not None else vram.snapshot()
            arbitration = vram.judge_profile(
                snap, min_free_mib=self.cfg.judge_gpu_min_free_mib, alert_c=self.cfg.thermal_alert_c
            )
            if arbitration["profile"] == "blocked":
                return {"ok": False, "error": f"judge blocked: {arbitration['reason']}"}
            profile = arbitration["profile"]
        if profile == "gpu":
            missing = [str(p) for p in (self.cfg.judge_model_dir / SHARD_1, self.cfg.judge_model_dir / SHARD_2, MTP_DRAFT)
                       if not p.is_file()]
            if missing:
                return {"ok": False, "error": f"judge weights missing: {missing}"}
        self.dir.mkdir(parents=True, exist_ok=True)
        cmd = judge_command(self.cfg, profile=profile)
        with self.log_path.open("ab") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=log, start_new_session=True)
        self.pid_path.write_text(str(proc.pid), encoding="utf-8")
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return {"ok": False, "error": f"llama-server exited early (code {proc.returncode}); see {self.log_path}",
                        "pid": proc.pid}
            if health(self.cfg)["ok"]:
                report = {"ok": True, "pid": proc.pid, "port": self.cfg.judge_port, "profile": profile}
                if self.ledger is not None:
                    self.ledger.record("judge_started", {"pid": proc.pid, "port": self.cfg.judge_port, "profile": profile})
                return report
            time.sleep(1.0)
        return {"ok": False, "error": f"judge not healthy within {wait_s}s; see {self.log_path}", "pid": proc.pid}

    def stop(self) -> dict[str, Any]:
        if not self.pid_path.is_file():
            return {"ok": False, "error": "no judge pidfile; server managed externally, not killing unknown process"}
        pid = int(self.pid_path.read_text(encoding="utf-8").strip())
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            self.pid_path.unlink(missing_ok=True)
            return {"ok": True, "already_stopped": True, "pid": pid}
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                self.pid_path.unlink(missing_ok=True)
                if self.ledger is not None:
                    self.ledger.record("judge_stopped", {"pid": pid})
                return {"ok": True, "pid": pid}
            time.sleep(0.5)
        return {"ok": False, "error": f"judge pid {pid} did not exit within 90s", "pid": pid}

    def backend(self) -> OpenAICompatBackend:
        return OpenAICompatBackend(
            f"http://127.0.0.1:{self.cfg.judge_port}", model=JUDGE_ALIAS, name="judge", timeout_s=600.0
        )


@contextmanager
def judge_session(cfg: DualConfig, ledger: DualLedger | None = None, *,
                  profile: str = "auto", wait_s: float = 240.0) -> Iterator[OpenAICompatBackend]:
    server = JudgeServer(cfg, ledger)
    result = server.start(profile=profile, wait_s=wait_s)
    if not result.get("ok"):
        raise BackendError(f"judge unavailable: {result.get('error')}")
    try:
        yield server.backend()
    finally:
        server.stop()
