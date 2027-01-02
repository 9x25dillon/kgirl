"""Mind A: the constantly-evolving kgirl-native TA-ULS learner.

Wraps the proven closed loop (SFT -> distill -> morph -> quantize -> atomic promote -> hot-serve)
from kgirl.tauls.session_evolve. Every cycle is recorded in the hash-chained dual ledger.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

from kgirl.harness.llm.tauls_backend import TAULSBackend
from kgirl.tauls.session_evolve import SessionEvolveConfig, SessionEvolveReport, _point_active, run_session_evolve

from .config import DualConfig
from .ledger import DualLedger


class MindA:
    def __init__(self, cfg: DualConfig, ledger: DualLedger | None = None):
        self.cfg = cfg
        self.ledger = ledger
        self.state_dir = cfg.mind_a_dir / "lifecycle"

    @property
    def channel_sft_path(self) -> Path:
        return self.cfg.home / "channel" / "session_sft.jsonl"

    def _resolve_sft_paths(self, sft_paths: Sequence[str | Path]) -> list[str]:
        if sft_paths:
            return [str(path) for path in sft_paths]
        path = self.channel_sft_path
        if not path.is_file():
            raise ValueError(f"no SFT paths supplied and dual-channel SFT is missing: {path}")
        return [str(path)]

    def evolve(
        self,
        sft_paths: Sequence[str | Path] = (),
        *,
        roots: Sequence[str | Path] = (),
        preset: str = "small",
        dry_run: bool = False,
        device: str = "auto",
        log: Callable = print,
        **overrides: Any,
    ) -> SessionEvolveReport:
        resolved_sft_paths = self._resolve_sft_paths(sft_paths)
        cfg = SessionEvolveConfig(
            state_dir=str(self.state_dir),
            roots=[str(r) for r in roots],
            sft_paths=resolved_sft_paths,
            preset=preset,
            device=device,
            dry_run=dry_run,
            thermal_guard=True,
            **overrides,
        )
        previous = self.active_dir()
        report = run_session_evolve(cfg, log=log)
        nlls = [report.baseline_nll, report.post_distil_nll, report.final_dense_nll, report.final_inference_nll]
        if any(v is not None and not math.isfinite(v) for v in nlls):
            rb = self.rollback(previous)
            if not rb["ok"]:
                active = self.state_dir / "active"
                if active.is_symlink():
                    active.unlink()
                rb = {"ok": True, "quarantined": True, "error": None}
            if self.ledger is not None:
                self.ledger.record("mind_a_nan_abort", {"generation": report.generation, "rollback": rb})
            raise ValueError(
                f"evolution produced NaN evaluations (generation {report.generation}); the corpus is too small "
                "for the preset context — pass more SFT/roots, or a smaller model_set ctx with a larger val_permille"
            )
        if self.ledger is not None:
            self.ledger.record("mind_a_evolve", {
                "generation": report.generation,
                "dry_run": report.dry_run,
                "sft_rows": report.sft_rows,
                "baseline_nll": report.baseline_nll,
                "final_inference_nll": report.final_inference_nll,
                "active_dir": report.active_dir,
                "bank_head": report.bank_head,
                "seconds": report.seconds,
            })
        return report

    def active_dir(self) -> Path | None:
        active = self.state_dir / "active"
        return active.resolve() if active.exists() else None

    def backend(self, **kwargs: Any) -> TAULSBackend:
        active = self.active_dir()
        if active is None:
            raise RuntimeError("no active Mind A generation; run evolve first")
        return TAULSBackend(active, **kwargs)

    def rollback(self, target: Path | None) -> dict[str, Any]:
        """Point `active` back at `target`, the generation that was live before the cycle. The newest other folder
        is not a substitute: after a red cycle it is a generation the gates already rejected."""
        active = self.state_dir / "active"
        cur = self.active_dir()
        if target is None:
            return {"ok": False, "error": "no prior generation to roll back to"}
        if not (target / "model.pt").is_file():
            return {"ok": False, "error": f"rollback target is missing: {target}"}
        _point_active(active, target)
        if self.ledger is not None:
            self.ledger.record("mind_a_rollback", {"from": str(cur) if cur else None, "to": str(target)})
        return {"ok": True, "active_dir": str(target)}

    def status(self) -> dict[str, Any]:
        history = self.state_dir / "history.jsonl"
        generations = 0
        last: dict[str, Any] = {}
        if history.is_file():
            lines = [ln for ln in history.read_text(encoding="utf-8").splitlines() if ln.strip()]
            generations = len(lines)
            if lines:
                last = json.loads(lines[-1])
        active = self.active_dir()
        return {
            "state_dir": str(self.state_dir),
            "generations": generations,
            "active_dir": str(active) if active else None,
            "last": last,
        }
