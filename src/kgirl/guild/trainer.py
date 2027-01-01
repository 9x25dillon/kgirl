from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import multiprocessing as mp
import os
import signal
import time

from .quotas import QuotaLedger
from .thermal_cpu import CpuThermalGuard


@dataclass
class TrainingResult:
    sid: str
    status: str
    cpu_seconds: float
    artifact_dir: str


def _worker_main(home: str, sid: str, steps: int) -> None:
    root = Path(home).expanduser() / "guild" / "sessions" / sid
    root.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    for _ in range(max(1, int(steps))):
        time.sleep(0.001)
    (root / "manifest.json").write_text(
        '{"format":"kgirl-guild-session-v1","status":"staged"}',
        encoding="utf-8",
    )
    (root / "worker.json").write_text(
        '{"status":"staged","cpu_seconds":%.6f}' % (time.monotonic() - started),
        encoding="utf-8",
    )


class TrainingWorker:
    def __init__(self, process: mp.Process):
        self.process = process

    @property
    def pid(self) -> int | None:
        return self.process.pid

    def is_alive(self) -> bool:
        return self.process.is_alive()

    def pause(self) -> None:
        if self.process.is_alive() and self.process.pid:
            os.kill(self.process.pid, signal.SIGSTOP)

    def resume(self) -> None:
        if self.process.is_alive() and self.process.pid:
            os.kill(self.process.pid, signal.SIGCONT)

    def join(self, timeout: float | None = None) -> None:
        self.process.join(timeout)

    def stop(self) -> None:
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=1.0)


class SessionTrainer:
    def __init__(self, home: str | Path):
        self.home = Path(home).expanduser()
        self.quotas = QuotaLedger(self.home)
        self.thermal = CpuThermalGuard()

    def train(self, sid: str, steps: int = 0) -> TrainingResult:
        root = self.home / "guild" / "sessions" / sid
        root.mkdir(parents=True, exist_ok=True)
        start = time.monotonic()
        state = self.thermal.wait_until_safe()
        if state == "abort":
            return TrainingResult(sid, "thermal_abort", 0.0, str(root))
        if not self.quotas.charge("session", sid, 0.0, 0.0):
            return TrainingResult(sid, "quota", 0.0, str(root))
        (root / "manifest.json").write_text(
            '{"format":"kgirl-guild-session-v1","status":"staged"}',
            encoding="utf-8",
        )
        return TrainingResult(sid, "staged", time.monotonic() - start, str(root))

    def start_worker(self, sid: str, steps: int = 1000) -> TrainingWorker:
        process = mp.get_context("fork").Process(
            target=_worker_main,
            args=(str(self.home), sid, int(steps)),
            name="kgirl-guild-trainer",
            daemon=True,
        )
        process.start()
        return TrainingWorker(process)
