"""Fallback state transitions that preserve every failed decision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from kgirl.truth import DisclosureKernel, EvidenceLevel


@dataclass(frozen=True)
class FallbackState:
    action_id: str
    phase: str
    timer_started: bool
    frozen: bool
    fail_record: dict[str, Any]
    snapshot_record: dict[str, Any] | None = None


class FallbackProtocol:
    def __init__(self, disclosure: DisclosureKernel) -> None:
        self.disclosure = disclosure
        self._states: dict[str, FallbackState] = {}

    def trigger(
        self,
        *,
        action_id: str,
        action: str,
        reason: str,
        measured: Mapping[str, Any] | None = None,
        threshold_name: str | None = None,
        threshold: Any = None,
        evidence_level: EvidenceLevel | str = EvidenceLevel.L1,
        seed: int | float | str | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> FallbackState:
        details = dict(context or {})
        details.update({"reason": reason, "timer_started_before_record": False})
        fail_record = self.disclosure.fail(
            action_id=action_id,
            action=action,
            evidence_level=evidence_level,
            measured=measured,
            threshold_name=threshold_name,
            threshold=threshold,
            seed=seed,
            context=details,
        )
        state = FallbackState(
            action_id=action_id,
            phase="FALLBACK",
            timer_started=True,
            frozen=False,
            fail_record=fail_record,
        )
        self._states[action_id] = state
        return state

    def timeout(
        self,
        *,
        action_id: str,
        known: Mapping[str, Any],
        seed: int | float | str | None = None,
    ) -> FallbackState:
        state = self._states.get(action_id)
        if state is None:
            raise KeyError(f"no active fallback for {action_id!r}")
        if state.frozen:
            return state
        snapshot = self.disclosure.force_disclose(
            action_id=action_id,
            known={
                "phase": "FROZEN",
                "reason": "heartbeat_timeout",
                "prior_fail_seq": state.fail_record["seq"],
                "known": dict(known),
            },
            seed=seed,
        )
        frozen = FallbackState(
            action_id=action_id,
            phase="FROZEN",
            timer_started=True,
            frozen=True,
            fail_record=state.fail_record,
            snapshot_record=snapshot,
        )
        self._states[action_id] = frozen
        return frozen
