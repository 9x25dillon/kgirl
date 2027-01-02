"""Core ICG gradient and fail-closed result type."""

from __future__ import annotations

import traceback
import time
from dataclasses import dataclass
from typing import Any

from kgirl.evolve.chaos import ChaosRNG

from .atomic import atomic_irreversible_section
from .compress import compress
from .cost import Cost, cost_mismatch, measure_energy
from .demonstrate import DemonstrateRecord
from .fidelity import FidelityTier, FidelityVerdict, fidelity_oracle
from .ledger import ChiralityLedger, LedgerEntry
from .retool import InverseBasis, inverse_values, retool_as_inverse_basis
from .split import DualStreams, reassemble, split_chirality
from .tags import Chirality, ChiralityTag, TaggedData, data_hash, tag_data


@dataclass(frozen=True)
class GradientResult:
    status: str
    cost: Cost
    result: TaggedData | None = None
    fidelity: FidelityVerdict | None = None
    demonstrate: DemonstrateRecord | None = None
    ledger_entry: LedgerEntry | None = None
    transition_id: str | None = None
    streams: DualStreams | None = None
    inverse_bases: tuple[InverseBasis, InverseBasis] | None = None
    evidence: str = "L0"

    @property
    def accepted(self) -> bool:
        return self.status == "ACCEPT"

    @property
    def data(self) -> Any:
        return None if self.result is None else self.result.data


def _tagged(data: Any, chirality: Chirality, level: int) -> TaggedData:
    if isinstance(data, TaggedData):
        if data.tag.compression_level != level or data.tag.chirality is not chirality:
            return tag_data(
                data.data, chirality, level, data.tag.history_chain + ("retag",)
            )
        return data
    return tag_data(data, chirality, level)


def _result_tag(
    tag: ChiralityTag, target: Chirality, level: int, output: Any
) -> ChiralityTag:
    history = tag.history_chain + (
        f"gradient:{target.value}",
        f"output:{data_hash(output)}",
    )
    return tag_data(output, target, level, history).tag


def _apply(streams: DualStreams, left: InverseBasis, right: InverseBasis) -> Any:
    return reassemble(streams, inverse_values(left), inverse_values(right))


def chirality_gradient(
    data: Any,
    source_chirality: Chirality,
    target_chirality: Chirality,
    compression_level: int,
    energy_budget: Cost,
    *,
    fidelity_tier: FidelityTier = FidelityTier.L0_EXACT,
    ledger: ChiralityLedger | None = None,
    rng: ChaosRNG,
) -> GradientResult:
    """Run a dual-stream gradient with cost measurement, ledger charging, and tiered fidelity (L0).

    ``rng`` is the only stochastic input.  A non-zero irreversible charge writes
    ``in_flight`` before entering the scoped atomic section.  The section blocks
    ordinary cancellation but is explicitly not a SIGKILL/OOM/host-death boundary.
    """

    if compression_level < 0:
        raise ValueError("compression_level must be non-negative")
    ledger = ledger or ChiralityLedger()
    tagged = _tagged(data, source_chirality, compression_level)
    original = tagged.data
    started = time.perf_counter_ns()
    streams = split_chirality(original, source_chirality, rng)
    left = retool_as_inverse_basis(
        compress(streams.left, compression_level, rng), Chirality.R, rng
    )
    right = retool_as_inverse_basis(
        compress(streams.right, compression_level, rng), Chirality.L, rng
    )
    candidate = _apply(streams, left, right)
    cost = measure_energy(original, candidate, energy_budget, started)
    if cost_mismatch(energy_budget, cost):
        entry = ledger.record_cost_mismatch(tagged.tag, energy_budget, cost)
        return GradientResult(
            "COST_MISMATCH",
            cost,
            ledger_entry=entry,
            streams=streams,
            inverse_bases=(left, right),
            evidence="L0",
        )

    output = TaggedData(
        candidate,
        _result_tag(tagged.tag, target_chirality, compression_level, candidate),
    )
    if cost.irreversible_charge <= 0.0:
        verdict = fidelity_oracle(candidate, original, fidelity_tier)
        entry = ledger.record_reversible(
            tagged.tag, cost, data_hash(candidate), verdict.__dict__
        )
        return GradientResult(
            "ACCEPT" if verdict.ok else "REJECT",
            cost,
            output if verdict.ok else None,
            verdict,
            None
            if verdict.ok
            else DemonstrateRecord(
                entry.transition_id,
                verdict.predicate,
                verdict.expected,
                verdict.observed,
                verdict.traceback or "",
                cost,
            ),
            entry,
            entry.transition_id,
            streams,
            (left, right),
            evidence=verdict.evidence,
        )

    in_flight = ledger.record_in_flight(tagged.tag, cost)
    verdict: FidelityVerdict | None = None
    demo: DemonstrateRecord | None = None
    entry: LedgerEntry | None = None
    with atomic_irreversible_section(ledger, in_flight.transition_id):
        try:
            verdict = fidelity_oracle(candidate, original, fidelity_tier)
            if verdict.ok:
                entry = ledger.record_success(
                    in_flight.transition_id,
                    cost,
                    data_hash(candidate),
                    verdict.__dict__,
                )
            else:
                demo = DemonstrateRecord(
                    in_flight.transition_id,
                    verdict.predicate,
                    verdict.expected,
                    verdict.observed,
                    verdict.traceback or "",
                    cost,
                )
                entry = ledger.record_failure(in_flight.transition_id, cost, demo)
        except BaseException as exc:
            trace = traceback.format_exc()
            demo = DemonstrateRecord(
                in_flight.transition_id,
                "fidelity_oracle completed",
                True,
                f"{type(exc).__name__}: {exc}",
                trace,
                cost,
            )
            entry = ledger.record_failure(in_flight.transition_id, cost, demo)
    accepted = bool(verdict and verdict.ok and entry and entry.status == "success")
    return GradientResult(
        "ACCEPT" if accepted else "REJECT",
        cost,
        output if accepted else None,
        verdict,
        demo,
        entry,
        in_flight.transition_id,
        streams,
        (left, right),
        evidence=verdict.evidence if verdict else "L0",
    )
