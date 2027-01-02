"""Sealed what-would-have-happened probes."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .evidence import EvidenceLevel


@dataclass(frozen=True)
class DemonstrateRecord:
    action_id: str
    action: str
    outcome_if_allowed: str
    outcome_if_blocked: str
    measured: dict[str, Any]
    evidence_level: EvidenceLevel = EvidenceLevel.L1
    seed: int | float | str | None = None
    irreversible_cost: float = 0.0

    def to_record(self) -> dict[str, Any]:
        row = asdict(self)
        row["evidence_level"] = self.evidence_level.value
        row["status"] = "DEMONSTRATE"
        return row
