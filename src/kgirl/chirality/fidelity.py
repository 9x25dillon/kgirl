"""Tiered, non-upgradable fidelity predicates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .tags import canonical_bytes


class FidelityTier(Enum):
    L0_EXACT = "L0_EXACT"
    L1_DISTRIBUTION = "L1_DISTRIBUTION"
    L2_PROXY = "L2_PROXY"


@dataclass(frozen=True)
class FidelityVerdict:
    tier: FidelityTier
    ok: bool
    predicate: str
    expected: Any
    observed: Any
    traceback: str | None = None
    evidence: str = "L0"


def _numbers(value: Any) -> list[float]:
    if isinstance(value, (bytes, bytearray)):
        return [float(v) for v in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return [float(value)]
    if isinstance(value, (str, bytes, bytearray)):
        return []
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for item in value:
            out.extend(_numbers(item))
        return out
    return []


def _summary(value: Any) -> tuple[int, float, float]:
    vals = _numbers(value)
    if not vals:
        return (0, 0.0, 0.0)
    mean = sum(vals) / len(vals)
    variance = sum((v - mean) ** 2 for v in vals) / len(vals)
    return len(vals), mean, variance


def _distribution(
    left: Any, right: Any, bins: int = 16
) -> tuple[dict[str, Any], dict[str, Any]]:
    left_values, right_values = _numbers(left), _numbers(right)
    all_values = left_values + right_values
    if not left_values or not right_values:
        empty_left = {
            "count": len(left_values),
            "mean": 0.0,
            "variance": 0.0,
            "histogram": [],
        }
        empty_right = {
            "count": len(right_values),
            "mean": 0.0,
            "variance": 0.0,
            "histogram": [],
        }
        return empty_left, empty_right
    lo, hi = min(all_values), max(all_values)

    def one(values: list[float]) -> dict[str, Any]:
        count, mean, variance = _summary(values)
        histogram = [0.0] * bins
        if hi == lo:
            histogram[0] = 1.0
        else:
            for value in values:
                slot = min(bins - 1, max(0, int((value - lo) / (hi - lo) * bins)))
                histogram[slot] += 1.0
            histogram = [value / count for value in histogram]
        return {
            "count": count,
            "mean": mean,
            "variance": variance,
            "histogram": histogram,
        }

    return one(left_values), one(right_values)


def fidelity_oracle(
    result: Any, original: Any, tier: FidelityTier, threshold: float | None = None
) -> FidelityVerdict:
    """Measure only the declared tier; L2 is a computational proxy, never a physical claim."""

    if tier is FidelityTier.L0_EXACT:
        expected = canonical_bytes(original).hex()
        observed = canonical_bytes(result).hex()
        return FidelityVerdict(
            tier,
            observed == expected,
            "canonical_bytes(result) == canonical_bytes(original)",
            expected,
            observed,
        )
    if tier is FidelityTier.L1_DISTRIBUTION:
        expected, observed = _distribution(original, result)
        tol = 0.10 if threshold is None else threshold
        mean_scale = max(1.0, abs(expected["mean"]), abs(observed["mean"]))
        variance_scale = max(1.0, abs(expected["variance"]), abs(observed["variance"]))
        histogram_distance = sum(
            abs(a - b) for a, b in zip(expected["histogram"], observed["histogram"])
        )
        ok = (
            abs(expected["mean"] - observed["mean"]) / mean_scale <= tol
            and abs(expected["variance"] - observed["variance"]) / variance_scale <= tol
            and histogram_distance <= 2.0 * tol
        )
        return FidelityVerdict(
            tier,
            ok,
            "mean, variance, and normalized histogram remain within tolerance",
            expected,
            {**observed, "histogram_l1": histogram_distance},
        )
    expected = _summary(original)
    observed = _summary(result)
    tol = 0.05 if threshold is None else threshold
    scale = max(1.0, abs(expected[1]), abs(expected[2]))
    ok = abs(observed[1] - expected[1]) / scale <= tol
    return FidelityVerdict(
        tier,
        ok,
        "declared proxy mean remains within tolerance",
        expected,
        observed,
        evidence="L2",
    )
