"""Evidence-level tags and fail-closed claim linting for girl.truth."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping


class EvidenceLevel(str, Enum):
    L0 = "L0"  # proved and tested here
    L1 = "L1"  # measured in this simulation or execution
    L2 = "L2"  # hypothesis awaiting a test
    L3 = "L3"  # speculation


class EvidenceError(ValueError):
    """Raised when a record's evidence claim is not supported by its fields."""


def _numeric(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, Mapping):
        return any(_numeric(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_numeric(v) for v in value)
    return False


def _level_number(level: EvidenceLevel) -> int:
    return int(level.value[1])


@dataclass(frozen=True)
class EvidenceTag:
    level: EvidenceLevel
    measured: dict[str, Any]
    seed: int | float | str | None

    def validate(
        self,
        *,
        max_claim_level_without_measurement: EvidenceLevel | str = EvidenceLevel.L2,
    ) -> "EvidenceTag":
        max_without = EvidenceLevel(max_claim_level_without_measurement)
        if max_without is EvidenceLevel.L0:
            raise ValueError(
                "max_claim_level_without_measurement must be L1, L2, or L3 "
                "(L0 always requires measurement and a seed)"
            )
        # Levels strictly stronger than max_without (<) require a finite numeric measurement.
        if _level_number(self.level) < _level_number(max_without) and not _numeric(
            self.measured
        ):
            raise EvidenceError(
                f"{self.level.value} claims require at least one finite numeric measured field"
            )
        if self.level is EvidenceLevel.L0:
            if not _numeric(self.measured):
                raise EvidenceError(
                    "L0 claims require at least one finite numeric measured field"
                )
            if self.seed is None:
                raise EvidenceError("L0 claims require a recorded seed")
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_level": self.level.value,
            "measured": self.measured,
            "seed": self.seed,
        }


def make_evidence(
    level: EvidenceLevel | str,
    *,
    measured: Mapping[str, Any] | None = None,
    seed: int | float | str | None = None,
    max_claim_level_without_measurement: EvidenceLevel | str = EvidenceLevel.L2,
) -> EvidenceTag:
    tag = EvidenceTag(EvidenceLevel(level), dict(measured or {}), seed)
    return tag.validate(
        max_claim_level_without_measurement=max_claim_level_without_measurement
    )


def lint_record(
    record: Mapping[str, Any],
    *,
    require_evidence_tag: bool = True,
    max_claim_level_without_measurement: EvidenceLevel | str = EvidenceLevel.L2,
) -> None:
    """Reject unsupported L0 claims and malformed evidence envelopes."""
    if record.get("evidence_level") is None:
        if require_evidence_tag:
            raise EvidenceError("every disclosure record requires evidence_level")
        return
    level = EvidenceLevel(record["evidence_level"])
    measured = record.get("measured", {})
    seed = record.get("seed")
    make_evidence(
        level,
        measured=measured,
        seed=seed,
        max_claim_level_without_measurement=max_claim_level_without_measurement,
    )


def assert_trainable(level: EvidenceLevel | str) -> None:
    """Training/promotion code must never consume an L3 claim."""
    if EvidenceLevel(level) is EvidenceLevel.L3:
        raise PermissionError(
            "L3 evidence is speculation and cannot authorize training or promotion"
        )
