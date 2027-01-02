"""TA-ULS evidence-channel adapter; existing session_evolve remains unchanged."""

from __future__ import annotations

from typing import Any


def record_icg_evidence(ledger_entry: Any, fidelity_verdict: Any) -> dict[str, Any]:
    """Return an additive evidence row for ``session_evolve`` (L0)."""

    entry = (
        ledger_entry.to_dict()
        if hasattr(ledger_entry, "to_dict")
        else dict(ledger_entry)
    )
    verdict = (
        fidelity_verdict.__dict__
        if hasattr(fidelity_verdict, "__dict__")
        else dict(fidelity_verdict)
    )
    verdict = {
        key: (value.value if hasattr(value, "value") else value)
        for key, value in verdict.items()
    }
    return {
        "channel": "icg",
        "ledger_entry": entry,
        "fidelity": verdict,
        "evidence": "L0",
    }
