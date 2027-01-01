"""Spherical-harmonic-shaped coefficient stress path (L0/L1 computational evidence)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kgirl.evolve.chaos import ChaosRNG

from .atomic import atomic_irreversible_section
from .cost import Cost
from .fidelity import FidelityTier, fidelity_oracle
from .gradient import GradientResult
from .ledger import ChiralityLedger
from .tags import Chirality, data_hash, tag_data


@dataclass(frozen=True)
class HarmonicReport:
    degree_in: int
    compression_level: int
    degree_out: int
    fidelity: Any
    result: GradientResult
    evidence: str = "L0"


def harmonic_roundtrip(
    degree_in: int = 2190,
    compression_level: int = 300,
    degree_out: int = 200,
    *,
    rng: ChaosRNG,
    ledger: ChiralityLedger | None = None,
) -> GradientResult:
    """Generate, truncate, and expand deterministic coefficients; no astronomical constant is used."""

    if not (0 <= degree_out <= compression_level <= degree_in):
        raise ValueError("require 0 <= degree_out <= compression_level <= degree_in")
    ledger = ledger or ChiralityLedger()
    coefficients = tuple(float(v) for v in rng.normal(degree_in + 1))
    retained = coefficients[: compression_level + 1]
    expanded = retained[: degree_out + 1]
    verdict = fidelity_oracle(expanded, coefficients, FidelityTier.L1_DISTRIBUTION)
    tag = tag_data(
        coefficients,
        Chirality.L,
        compression_level,
        ("harmonic", f"degree:{degree_in}"),
    )
    cost = Cost(
        irreversible_flops=float(max(1, len(retained))),
        measured=True,
        declared_irreversible=float(max(1, len(retained))),
    )
    in_flight = ledger.record_in_flight(tag.tag, cost)
    from .demonstrate import DemonstrateRecord

    entry = None
    demo = None
    output = None
    with atomic_irreversible_section(ledger, in_flight.transition_id):
        if verdict.ok:
            entry = ledger.record_success(
                in_flight.transition_id, cost, data_hash(expanded), verdict.__dict__
            )
            output = tag_data(
                expanded,
                Chirality.R,
                degree_out,
                tag.tag.history_chain + ("harmonic:expanded",),
            )
        else:
            demo = DemonstrateRecord(
                in_flight.transition_id,
                verdict.predicate,
                verdict.expected,
                verdict.observed,
                "",
                cost,
            )
            entry = ledger.record_failure(in_flight.transition_id, cost, demo)
    return GradientResult(
        "ACCEPT" if verdict.ok else "REJECT",
        cost,
        output,
        verdict,
        demo,
        entry,
        in_flight.transition_id,
        evidence="L1",
    )
