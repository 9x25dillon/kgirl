"""Small bridge surface for agency ledgers and optional MatrixDB adapters."""

from __future__ import annotations

from typing import Any, Mapping, Protocol

from .negative import NegativeResultStore


class AppendOnlyLedger(Protocol):
    def append(self, record: Mapping[str, Any]) -> dict[str, Any]: ...


class DisclosureLedgerBridge:
    """Adapt Truth records to an existing append-only ledger without owning it."""

    def __init__(self, ledger: AppendOnlyLedger | NegativeResultStore):
        self.ledger = ledger

    def disclose(self, record: Mapping[str, Any]) -> dict[str, Any]:
        return self.ledger.append(record)

    def disclose_negative(self, record: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(record)
        payload["status"] = "FAIL"
        return self.ledger.append(payload)
