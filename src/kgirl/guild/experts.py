from __future__ import annotations
from dataclasses import dataclass, field
from .support import support_count
@dataclass
class BetaExpert:
    lane: str
    alpha: float = 1.0
    beta: float = 1.0
    observations: int = 0
    def predict(self, *_args, **_kwargs) -> float:
        return self.alpha / (self.alpha + self.beta)
    def update(self, success: bool) -> None:
        self.observations += 1
        if success: self.alpha += 1
        else: self.beta += 1
    def resolve(self, *_args, **_kwargs) -> dict:
        support = support_count(self.observations)
        return {"prediction": self.predict(), "abstain": not support.supported,
                "reason": support.reason, "observations": self.observations}
