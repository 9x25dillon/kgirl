"""Read-only dual-mind state for the UI, polled in a thread worker (never blocks the loop)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from kgirl.dual import vram
from kgirl.dual.config import DualConfig
from kgirl.dual.ledger import DualLedger
from kgirl.dual.mind_a import MindA

MIND_B_EVENTS = ("cycle_start", "cycle_end", "temper_evidence", "judge_verdict", "promotion_decision")


class DualSource:
    def __init__(self, cfg: DualConfig | None = None, *,
                 gpu_probe: Callable | None = None, mem_probe: Callable | None = None,
                 ollama_probe: Callable | None = None):
        self.cfg = cfg or DualConfig.load()
        self.probes = {"gpu_probe": gpu_probe, "mem_probe": mem_probe, "ollama_probe": ollama_probe}

    def snapshot(self) -> dict[str, Any]:
        ledger = DualLedger(self.cfg.ledger_path)
        mind = MindA(self.cfg)
        events = ledger.events(limit=60)
        return {
            "mind_a": mind.status(),
            "ledger_head": ledger.head(),
            "ledger_ok": ledger.verify().get("ok", False),
            "tail": events[-10:],
            "cycles": [e for e in events if e.get("event") in MIND_B_EVENTS][-8:],
            "vram": vram.snapshot(**{k: p for k, p in self.probes.items() if p is not None}),
            "services": vram.service_ports(),
        }


def nll_series(mind_a_status: dict) -> list[float]:
    last = mind_a_status.get("last") or {}
    vals = []
    for key in ("baseline_nll", "post_distil_nll", "final_dense_nll", "final_inference_nll"):
        v = last.get(key)
        if isinstance(v, (int, float)):
            vals.append(float(v))
    return vals
