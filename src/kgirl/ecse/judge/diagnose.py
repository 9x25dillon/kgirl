from dataclasses import dataclass


@dataclass(frozen=True)
class RiskDiagnostic:
    score: float
    source: str
    failure_mode: str
    suggested_invariant: str | None = None
