from __future__ import annotations
from dataclasses import dataclass
from math import sqrt
@dataclass(frozen=True)
class SupportDecision:
    supported: bool
    reason: str
    count: int
    distance: float = 0.0
def minmax_support(value: float, low: float, high: float, margin: float = .10) -> bool:
    span = max(abs(high-low), 1e-12)
    return low - margin*span <= value <= high + margin*span
def support_count(observations: int, minimum: int = 3) -> SupportDecision:
    return SupportDecision(observations >= minimum, "supported" if observations >= minimum else "insufficient_support", observations)
def disagreement(values: list[float], threshold: float = .10) -> SupportDecision:
    if not values: return SupportDecision(False, "no_members", 0)
    spread = max(values) - min(values)
    return SupportDecision(spread <= threshold, "supported" if spread <= threshold else "ensemble_disagreement", len(values), spread)
