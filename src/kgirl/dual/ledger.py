from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from kgirl.vessel.matrixdb import MatrixDB


class DualLedger:
    """Hash-chained audit trail for dual-mind cycles, gates, promotions and rollbacks."""

    ENTITY = "dual"

    def __init__(self, path: str | Path):
        self._db = MatrixDB(path)
        if not self._db.has_entity(self.ENTITY):
            self._db.create_entity(self.ENTITY, {"schema": "kgirl.dual.ledger/v1"})

    def record(self, event: str, payload: dict[str, Any] | None = None) -> str:
        return self._db.append(self.ENTITY, event, payload or {}).hash

    def head(self) -> str:
        return self._db.head(self.ENTITY)

    def verify(self, expected_head: str | None = None, expected_seq: int | None = None) -> dict[str, Any]:
        return self._db.verify(self.ENTITY, expected_head=expected_head, expected_seq=expected_seq)

    def events(self, event: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return [asdict(ev) for ev in self._db.events(self.ENTITY, event=event, limit=limit)]
