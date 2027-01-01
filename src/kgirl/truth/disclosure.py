"""Disclosure kernel: every decision becomes an additive ledger row."""

from __future__ import annotations

import math
from typing import Any, Mapping

from .evidence import EvidenceLevel, _numeric, assert_trainable, lint_record
from .envelope import ThresholdDriftError, TruthEnvelope
from .negative import NegativeResultStore


class DisclosureKernel:
    def __init__(
        self, store: NegativeResultStore, envelope: TruthEnvelope | None = None
    ):
        if not isinstance(store, NegativeResultStore):
            raise TypeError("DisclosureKernel requires a NegativeResultStore")
        self.store = store
        self.envelope = envelope or TruthEnvelope()

    def emit(
        self,
        *,
        action_id: str,
        action: str,
        status: str,
        evidence_level: EvidenceLevel | str | None = None,
        measured: Mapping[str, Any] | None = None,
        threshold_name: str | None = None,
        threshold: Any = None,
        thresholds: Mapping[str, Any] | None = None,
        seed: int | float | str | None = None,
        irreversible_cost: float = 0.0,
        context: Mapping[str, Any] | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        if (
            isinstance(irreversible_cost, bool)
            or not math.isfinite(float(irreversible_cost))
            or float(irreversible_cost) < 0
        ):
            raise ValueError("irreversible_cost must be finite and non-negative")
        if self.envelope.require_negative_results and not isinstance(
            self.store, NegativeResultStore
        ):
            raise TypeError("require_negative_results requires a NegativeResultStore")
        cost = float(irreversible_cost)
        if (
            self.envelope.preserve_chirality_cost
            and status in {"FAIL", "REJECT", "BLOCKED"}
            and cost < 0
        ):
            raise ValueError("chirality cost cannot be negative on rejected actions")
        locked_thresholds = dict(thresholds or {})
        if threshold_name is not None:
            locked_thresholds.setdefault(threshold_name, threshold)
        for name, value in locked_thresholds.items():
            self.envelope.check_threshold(name, value)
        reserved = {
            "action_id",
            "action",
            "status",
            "evidence_level",
            "measured",
            "threshold_name",
            "threshold",
            "thresholds",
            "seed",
            "irreversible_cost",
            "context",
            "seq",
            "prev_hash",
            "record_hash",
        }
        overlap = reserved.intersection(extra)
        if overlap:
            raise ValueError(
                f"extra fields cannot override reserved disclosure fields: {sorted(overlap)}"
            )
        level = (
            EvidenceLevel(evidence_level).value if evidence_level is not None else None
        )
        row = dict(extra)
        row.update(
            {
                "action_id": action_id,
                "action": action,
                "status": status,
                "evidence_level": level,
                "measured": dict(measured or {}),
                "threshold_name": threshold_name,
                "threshold": threshold,
                "thresholds": locked_thresholds,
                "seed": seed,
                "irreversible_cost": cost,
                "context": dict(context or {}),
            }
        )
        lint_record(
            row,
            require_evidence_tag=self.envelope.require_evidence_tag,
            max_claim_level_without_measurement=self.envelope.max_claim_level_without_measurement,
        )
        return self.store.append(row)

    def require_record(self, **kwargs: Any) -> dict[str, Any]:
        return self.emit(**kwargs)

    def fail(self, *, action_id: str, action: str, **kwargs: Any) -> dict[str, Any]:
        return self.emit(action_id=action_id, action=action, status="FAIL", **kwargs)

    def handover(
        self, *, action_id: str, action: str, reason: str, **kwargs: Any
    ) -> dict[str, Any]:
        context = dict(kwargs.pop("context", {}) or {})
        context.update({"control_handed_to_user": True, "reason": reason})
        return self.emit(
            action_id=action_id,
            action=action,
            status="USER_HANDOVER",
            context=context,
            **kwargs,
        )

    def override(
        self, *, action_id: str, user: str, reason: str, signature: str | None = None
    ) -> dict[str, Any]:
        if not self.envelope.allow_user_override:
            raise PermissionError("user overrides are disabled by the TruthEnvelope")
        if not user.strip() or not reason.strip():
            raise ValueError("user and reason are required for an override")
        return self.emit(
            action_id=action_id,
            action="user_override",
            status="OVERRIDE",
            evidence_level=EvidenceLevel.L1,
            measured={"override": 1.0},
            seed=None,
            context={"user": user, "reason": reason, "signature": signature},
            original_action_id=action_id,
        )

    def promotion(
        self,
        *,
        action_id: str,
        gate_result: str,
        owner_signature: str | None = None,
        evidence_level: EvidenceLevel | str = EvidenceLevel.L1,
        measured: Mapping[str, Any] | None = None,
        seed: int | float | str | None = None,
    ) -> tuple[bool, dict[str, Any]]:
        level = EvidenceLevel(evidence_level)
        owner_signed = isinstance(owner_signature, str) and bool(
            owner_signature.strip()
        )
        if level is EvidenceLevel.L3:
            self.emit(
                action_id=action_id,
                action="model_promotion",
                status="PROMOTION_HOLD",
                evidence_level=level,
                measured=dict(measured or {"gate_pass": gate_result == "PASS"}),
                seed=seed,
                context={
                    "gate_result": gate_result,
                    "owner_signature_present": owner_signed,
                    "truth_envelope_signed": self.envelope.is_signed,
                    "reason": "L3 evidence cannot authorize promotion",
                },
            )
            assert_trainable(level)
        # A gate label is not a measurement: without one the answer is always HOLD,
        # and that HOLD must still reach the ledger instead of failing the tag check.
        has_measurement = _numeric(measured)
        approved = (
            gate_result == "PASS"
            and owner_signed
            and self.envelope.is_signed
            and has_measurement
        )
        status = "PROMOTION_APPROVED" if approved else "PROMOTION_HOLD"
        sealed = dict(measured or {})
        context = {
            "gate_result": gate_result,
            "owner_signature_present": owner_signed,
            "truth_envelope_signed": self.envelope.is_signed,
        }
        if not has_measurement:
            sealed["measurement_present"] = 0.0
            context["reason"] = "no finite numeric measurement was supplied"
        row = self.emit(
            action_id=action_id,
            action="model_promotion",
            status=status,
            evidence_level=level,
            measured=sealed,
            seed=seed,
            context=context,
        )
        return approved, row

    def force_disclose(
        self,
        *,
        action_id: str,
        known: Mapping[str, Any],
        seed: int | float | str | None = None,
    ) -> dict[str, Any]:
        return self.emit(
            action_id=action_id,
            action="force_disclose",
            status="SNAPSHOT",
            evidence_level=EvidenceLevel.L1,
            measured={"known_fields": float(len(known))},
            seed=seed,
            context={"known": dict(known)},
        )


__all__ = ["DisclosureKernel", "ThresholdDriftError"]
