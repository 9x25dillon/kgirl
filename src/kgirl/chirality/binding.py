"""Hierarchical binding proxy, explicitly not an astronomical model (L1)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from kgirl.evolve.chaos import ChaosRNG


@dataclass(frozen=True)
class BindingResult:
    bound: bool
    max_displacement: float
    escape_speed_threshold: float
    capacity_threshold: float
    steps: int
    evidence: str = "L1"


def binding_test(
    base_embedding: Sequence[float],
    companion_embedding: Sequence[float],
    capacity_threshold: float,
    escape_speed_threshold: float,
    steps: int = 32,
    *,
    rng: ChaosRNG,
) -> BindingResult:
    if len(base_embedding) != len(companion_embedding):
        raise ValueError("embeddings must have equal dimension")
    if steps < 1 or capacity_threshold < 0 or escape_speed_threshold < 0:
        raise ValueError("steps and thresholds must be non-negative, with steps > 0")
    delta = [float(b) - float(c) for b, c in zip(base_embedding, companion_embedding)]
    max_displacement = math.sqrt(sum(v * v for v in delta))
    for _ in range(steps):
        for i in range(len(delta)):
            delta[i] = 0.97 * delta[i] + 0.01 * (float(rng.uniform()) * 2.0 - 1.0)
        max_displacement = max(max_displacement, math.sqrt(sum(v * v for v in delta)))
    gram_norm = math.sqrt(sum(float(v) * float(v) for v in base_embedding))
    capacity_bound = capacity_threshold * max(1.0, gram_norm)
    return BindingResult(
        max_displacement <= escape_speed_threshold
        and max_displacement <= capacity_bound,
        max_displacement,
        escape_speed_threshold,
        capacity_bound,
        steps,
    )
