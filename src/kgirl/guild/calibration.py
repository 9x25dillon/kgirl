from __future__ import annotations
def expected_calibration_error(probabilities: list[float], outcomes: list[float], bins: int = 10) -> float:
    if len(probabilities) != len(outcomes): raise ValueError("length mismatch")
    if not probabilities: return 0.0
    total = len(probabilities); error = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        members = [(p,y) for p,y in zip(probabilities,outcomes) if lo <= p < hi or (i == bins-1 and p == hi)]
        if members:
            error += len(members)/total * abs(sum(p for p,_ in members)/len(members) - sum(y for _,y in members)/len(members))
    return error
def brier_calibration(probabilities: list[float], outcomes: list[float]) -> dict[str,float]:
    if len(probabilities) != len(outcomes): raise ValueError("length mismatch")
    n = len(probabilities) or 1
    return {"brier": sum((p-y)**2 for p,y in zip(probabilities,outcomes))/n,
            "ece": expected_calibration_error(probabilities,outcomes)}
