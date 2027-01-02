"""A falsifiable rate report for ICG transitions (L2 until measured on a study)."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import Iterable

from .gradient import GradientResult


@dataclass(frozen=True)
class FlotensuateReport:
    phi_icg: float
    W: float
    E: float
    D: float
    I: float
    gated: bool
    status: str
    evidence: str = "L2"


def flotensuate_rate(
    transitions: Iterable[GradientResult],
    baseline_transitions: Iterable[GradientResult],
) -> FlotensuateReport:
    current = list(transitions)
    baseline = list(baseline_transitions)
    if not current:
        return FlotensuateReport(0.0, 0.0, 0.0, 0.0, 0.0, False, "FALSIFIED", "L2")
    E = mean(float(item.accepted) for item in current)
    D = mean(float(item.accepted) for item in baseline) if baseline else 0.0
    charges = [item.cost.irreversible_charge for item in current]
    denom = max(charges) if charges else 0.0
    W = mean(charges) / denom if denom > 0.0 else 0.0
    # Predictability proxy: if every outcome is identical, pre-run features can explain it completely.
    I = 1.0 if any(item.accepted != current[0].accepted for item in current) else 0.0
    gated = I > 0.5
    phi = (E - D) / W if W > 0 else 0.0
    return FlotensuateReport(
        phi, W, E, D, I, gated, "MEASURED" if gated else "FALSIFIED", "L2"
    )
