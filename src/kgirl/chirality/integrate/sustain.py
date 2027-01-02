"""Signed change-record adapter for the sustain/DHF review pane."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, is_dataclass
from typing import Any


def sustain_change_record(
    ledger_entry: Any, demonstrate: Any | None = None
) -> dict[str, Any]:
    entry = (
        ledger_entry.to_dict()
        if hasattr(ledger_entry, "to_dict")
        else dict(ledger_entry)
    )
    record = {
        "change_id": entry.get("transition_id"),
        "ledger": entry,
        "demonstrate": asdict(demonstrate)
        if demonstrate is not None and is_dataclass(demonstrate)
        else demonstrate,
        "evidence": "L0",
    }
    record["signature"] = hashlib.sha256(
        json.dumps(record, sort_keys=True, default=str).encode()
    ).hexdigest()
    return record


def dhf_export(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a JSON-ready design-history fragment containing ICG records (L0)."""

    return {"module": "kgirl.chirality", "records": list(records), "evidence": "L0"}
