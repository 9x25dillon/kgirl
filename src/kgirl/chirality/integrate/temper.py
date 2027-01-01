"""Fail-closed TEMPER adapter."""

from __future__ import annotations

from typing import Any, Iterable


def evaluate_icg_entries(icg_entries: Iterable[Any]) -> dict[str, Any]:
    entries = list(icg_entries)
    problems: list[str] = []
    statuses: dict[str, set[str]] = {}
    for entry in entries:
        transition_id = getattr(entry, "transition_id", None) or entry.get(
            "transition_id"
        )
        status = getattr(entry, "status", None) or entry.get("status")
        statuses.setdefault(str(transition_id), set()).add(str(status))
    for entry in entries:
        status = getattr(entry, "status", None) or entry.get("status")
        transition_id = getattr(entry, "transition_id", None) or entry.get(
            "transition_id"
        )
        if status in {"REJECT", "failure", "COST_MISMATCH", "exception"}:
            problems.append(f"ICG status {status} blocks promotion")
        if status == "in_flight" and not (
            {"success", "failure", "exception"}
            & statuses.get(str(transition_id), set())
        ):
            problems.append("orphaned ICG in_flight row blocks promotion")
        if status in {"success", "ACCEPT"}:
            payload = getattr(entry, "payload", {}) or entry.get("payload", {})
            verdict = payload.get("verdict", {})
            if verdict and verdict.get("ok") is False:
                problems.append("ICG fidelity verdict failed")
    return {
        "pass": not problems,
        "problems": problems,
        "entries": len(entries),
        "evidence": "L0",
    }
