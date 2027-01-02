"""Agency decisions that cannot return before truth disclosure."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from kgirl.truth import DisclosureKernel, EvidenceLevel


@dataclass(frozen=True)
class AgencyDecision:
    action_id: str
    decision: str
    frozen: bool
    record: dict[str, Any]


class AgencyController:
    def __init__(self, disclosure: DisclosureKernel) -> None:
        self.disclosure = disclosure

    def evaluate(
        self,
        *,
        action_id: str,
        action: str,
        allow: bool,
        measured: Mapping[str, Any] | None = None,
        threshold_name: str | None = None,
        threshold: Any = None,
        evidence_level: EvidenceLevel | str = EvidenceLevel.L1,
        seed: int | float | str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> AgencyDecision:
        details = dict(context or {})
        details["requested_allow"] = bool(allow)
        if allow:
            record = self.disclosure.require_record(
                action_id=action_id,
                action=action,
                status="ALLOW",
                evidence_level=evidence_level,
                measured=measured,
                threshold_name=threshold_name,
                threshold=threshold,
                seed=seed,
                context=details,
            )
            return AgencyDecision(action_id, "ALLOW", False, record)
        record = self.disclosure.fail(
            action_id=action_id,
            action=action,
            evidence_level=evidence_level,
            measured=measured,
            threshold_name=threshold_name,
            threshold=threshold,
            seed=seed,
            context=details,
        )
        return AgencyDecision(action_id, "FALLBACK", False, record)
