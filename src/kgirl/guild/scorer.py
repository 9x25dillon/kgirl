from __future__ import annotations
from dataclasses import dataclass
import math
@dataclass
class EProcess:
    value: float = 1.0
    alpha: float = 0.005
    observations: int = 0
    def update(self, gain: float) -> float:
        # Bounded non-negative betting update; gain is expert loss minus incumbent loss.
        bet = max(-1.0, min(1.0, float(gain)))
        self.value *= max(1e-12, 1.0 + 0.5 * bet)
        self.observations += 1
        return self.value
    @property
    def significant(self) -> bool:
        return self.value >= 1.0 / self.alpha
def brier(prediction: float, outcome: float) -> float:
    return (float(prediction) - float(outcome)) ** 2
def score_pair(expert: list[float], incumbent: list[float], outcomes: list[float], alpha: float = .005) -> EProcess:
    if not (len(expert) == len(incumbent) == len(outcomes)): raise ValueError("length mismatch")
    e = EProcess(alpha=alpha)
    for p, q, y in zip(expert, incumbent, outcomes):
        e.update(brier(q, y) - brier(p, y))
    return e
