"""Hash-chained ICG ledger with an optional MatrixDB mirror."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .cost import Cost
from .demonstrate import DemonstrateRecord
from .tags import ChiralityTag

GENESIS = "0" * 64


def _normalise(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Cost):
        return value.to_dict()
    if isinstance(value, DemonstrateRecord):
        return {
            "transition_id": value.transition_id,
            "predicate": value.predicate,
            "expected": _normalise(value.expected),
            "observed": _normalise(value.observed),
            "traceback": value.traceback,
            "cost_charged": value.cost_charged.to_dict(),
            "evidence": value.evidence,
        }
    if hasattr(value, "to_dict") and not isinstance(value, dict):
        return _normalise(value.to_dict())
    if isinstance(value, dict):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(
        _normalise(value),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


@dataclass(frozen=True)
class LedgerEntry:
    transition_id: str
    sequence: int
    status: str
    timestamp: float
    payload: dict[str, Any]
    previous_hash: str
    hash: str
    evidence: str = "L0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "sequence": self.sequence,
            "status": self.status,
            "timestamp": self.timestamp,
            "payload": self.payload,
            "previous_hash": self.previous_hash,
            "hash": self.hash,
            "evidence": self.evidence,
        }


class ChiralityLedger:
    """Thread-safe append-only ledger; its verifier detects edits, gaps, and reordering (L0)."""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._lock = threading.RLock()
        self._counter = 0

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        with self._lock:
            return tuple(self._entries)

    @property
    def head(self) -> str:
        return self._entries[-1].hash if self._entries else GENESIS

    def new_transition_id(self) -> str:
        with self._lock:
            self._counter += 1
            raw = f"{self.head}:{self._counter}:{time.time_ns()}".encode()
            return "icg-" + hashlib.sha256(raw).hexdigest()[:20]

    @staticmethod
    def _tag_payload(tag: ChiralityTag | None) -> dict[str, Any] | None:
        return None if tag is None else tag.to_dict()

    def _append(
        self, status: str, transition_id: str, payload: dict[str, Any]
    ) -> LedgerEntry:
        with self._lock:
            payload = _normalise(payload)
            sequence = len(self._entries)
            timestamp = time.time()
            body = {
                "transition_id": transition_id,
                "sequence": sequence,
                "status": status,
                "timestamp": timestamp,
                "payload": payload,
            }
            digest = hashlib.sha256(
                (self.head + "\0" + _canonical(body)).encode()
            ).hexdigest()
            entry = LedgerEntry(
                transition_id, sequence, status, timestamp, payload, self.head, digest
            )
            self._entries.append(entry)
            return entry

    def record_in_flight(
        self, tag: ChiralityTag, cost: Cost, transition_id: str | None = None
    ) -> LedgerEntry:
        transition_id = transition_id or self.new_transition_id()
        return self._append(
            "in_flight",
            transition_id,
            {
                "tag": self._tag_payload(tag),
                "cost": cost.to_dict(),
                "cost_charged": cost.irreversible_charge,
            },
        )

    def record_success(
        self,
        transition_id: str,
        cost: Cost,
        result_hash: str,
        verdict: dict[str, Any] | None = None,
    ) -> LedgerEntry:
        return self._append(
            "success",
            transition_id,
            {
                "cost": cost.to_dict(),
                "cost_charged": cost.irreversible_charge,
                "result_hash": result_hash,
                "verdict": verdict or {},
            },
        )

    def record_failure(
        self, transition_id: str, cost: Cost, demonstrate: DemonstrateRecord
    ) -> LedgerEntry:
        return self._append(
            "failure",
            transition_id,
            {
                "cost": cost.to_dict(),
                "cost_charged": cost.irreversible_charge,
                "demonstrate": demonstrate,
            },
        )

    def record_exception(self, transition_id: str, error: BaseException) -> LedgerEntry:
        return self._append(
            "exception",
            transition_id,
            {"error_type": type(error).__name__, "error": str(error)},
        )

    def record_cost_mismatch(
        self, tag: ChiralityTag, declared: Cost, measured: Cost
    ) -> LedgerEntry:
        transition_id = self.new_transition_id()
        return self._append(
            "COST_MISMATCH",
            transition_id,
            {
                "tag": self._tag_payload(tag),
                "declared": declared.to_dict(),
                "measured": measured.to_dict(),
            },
        )

    def record_reversible(
        self, tag: ChiralityTag, cost: Cost, result_hash: str, verdict: dict[str, Any]
    ) -> LedgerEntry:
        return self._append(
            "reversible",
            self.new_transition_id(),
            {
                "tag": self._tag_payload(tag),
                "cost": cost.to_dict(),
                "result_hash": result_hash,
                "verdict": verdict,
            },
        )

    def verify(self) -> dict[str, Any]:
        with self._lock:
            previous = GENESIS
            for expected, entry in enumerate(self._entries):
                body = {
                    "transition_id": entry.transition_id,
                    "sequence": entry.sequence,
                    "status": entry.status,
                    "timestamp": entry.timestamp,
                    "payload": entry.payload,
                }
                digest = hashlib.sha256(
                    (previous + "\0" + _canonical(body)).encode()
                ).hexdigest()
                if (
                    entry.sequence != expected
                    or entry.previous_hash != previous
                    or entry.hash != digest
                ):
                    return {
                        "ok": False,
                        "length": len(self._entries),
                        "broken_at": expected,
                        "head": self.head,
                    }
                previous = entry.hash
            return {
                "ok": True,
                "length": len(self._entries),
                "broken_at": None,
                "head": previous,
            }


class MatrixDBLedger(ChiralityLedger):
    """Mirror ICG entries into an existing ``MatrixDB`` entity without changing its schema (L0)."""

    def __init__(self, matrixdb: Any, entity: str = "icg") -> None:
        super().__init__()
        self.matrixdb = matrixdb
        self.entity = entity
        if hasattr(matrixdb, "has_entity") and not matrixdb.has_entity(entity):
            matrixdb.create_entity(
                entity, {"module": "kgirl.chirality", "evidence": "L0"}
            )

    def _append(
        self, status: str, transition_id: str, payload: dict[str, Any]
    ) -> LedgerEntry:
        entry = super()._append(status, transition_id, payload)
        if hasattr(self.matrixdb, "append"):
            self.matrixdb.append(self.entity, "icg." + status, entry.to_dict())
        return entry

    def verify_matrixdb(self) -> dict[str, Any]:
        local = self.verify()
        remote = (
            self.matrixdb.verify(self.entity)
            if hasattr(self.matrixdb, "verify")
            else {"ok": True}
        )
        return {
            "ok": bool(local["ok"] and remote["ok"]),
            "local": local,
            "matrixdb": remote,
        }


from .atomic import atomic_irreversible_section  # re-export for compatibility
