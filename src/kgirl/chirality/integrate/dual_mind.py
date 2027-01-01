"""Dual-mind promotion conjunction adapter."""

from __future__ import annotations

from typing import Any, Iterable

from .temper import evaluate_icg_entries


def dual_mind_gate(
    icg_entries: Iterable[Any],
    flotensuate: Any | None = None,
    judge_accept: bool = True,
) -> dict[str, Any]:
    evidence = evaluate_icg_entries(icg_entries)
    rate_ok = flotensuate is None or bool(
        getattr(flotensuate, "gated", False) and getattr(flotensuate, "I", 0.0) > 0.5
    )
    ok = bool(evidence["pass"] and rate_ok and judge_accept)
    return {
        "pass": ok,
        "icg": evidence,
        "flotensuate": rate_ok,
        "judge": judge_accept,
        "evidence": "L0",
    }
