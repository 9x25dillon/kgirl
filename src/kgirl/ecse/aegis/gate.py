from collections.abc import Mapping
from time import monotonic

from .invariants import Invariant, InvariantState
from ..dial.config import FLOOR, SafetyFloor


class CommitGate:
    abort_on_flag = "hard"
    commit_gate_verification = "strict"

    def __init__(self, invariants: list[Invariant] | None = None) -> None:
        self.invariants = invariants if invariants is not None else []

    @property
    def safety_floor(self) -> SafetyFloor:
        return FLOOR

    def _passes(self, invariant: Invariant, action: object) -> bool:
        operator = invariant.bond_operator
        if callable(operator):
            try:
                return bool(operator(action))
            except Exception:
                return False
        if isinstance(operator, str) and isinstance(action, Mapping):
            return bool(action.get(operator, False))
        return False

    def check(self, action: object) -> tuple[bool, list[Invariant]]:
        started = monotonic()
        violated: list[Invariant] = []
        for invariant in tuple(self.invariants):
            if invariant.state is not InvariantState.ENFORCED:
                continue
            if not invariant.valid_machine_spec() or invariant.witnessed_violations < 1 or not self._passes(invariant, action):
                violated.append(invariant)
        _ = monotonic() - started
        return (not violated, violated)
