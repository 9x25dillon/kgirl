from typing import Any

from ..aegis.gate import CommitGate
from ..evolve.loop import EvolutionLoop
from ..lempo.operators import ordering
from .budget import PromptBudget


def run_ac8_trace() -> dict[str, Any]:
    loop = EvolutionLoop()
    invariant = loop.propose("generated-ordering-1", "ordering before <= after", lambda action: ordering(action, "before", "after"))
    loop.formalize(invariant)
    loop.sandbox(invariant, {"before": 2, "after": 1})
    loop.promote(invariant)
    gate = CommitGate([invariant])
    allowed, violated = gate.check({"before": 3, "after": 1})
    return {"events": ["OBSERVE", "HYPOTHESIZE", "FORMALIZE", "SANDBOX", "PROMOTE", "MONITOR"], "invariant": invariant, "blocked": not allowed, "violated": [item.id for item in violated]}


def soak_budget(steps: int = 10000, tokens_per_step: int = 64) -> int:
    budget = PromptBudget()
    maximum = 0
    for _ in range(max(0, steps)):
        budget.reset()
        maximum = max(maximum, budget.add(tokens_per_step))
    return maximum
