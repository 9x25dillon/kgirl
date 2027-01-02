from threading import RLock

from .config import DialParams, FLOOR, SafetyFloor
from .presets import PRESETS


class GenesisDial:
    def __init__(self, level: float = 5.0) -> None:
        self._lock = RLock()
        self._level = 0.0
        self._floor = FLOOR
        self.set_level(level)

    @property
    def level(self) -> float:
        with self._lock:
            return self._level

    @property
    def safety_floor(self) -> SafetyFloor:
        return self._floor

    def set_level(self, v: float) -> None:
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0.0 <= float(v) <= 10.0:
            raise ValueError("Genesis level must be a finite number in [0, 10]")
        with self._lock:
            self._level = float(v)

    def params(self) -> DialParams:
        with self._lock:
            level = self._level
        lower = min(int(level), 9)
        fraction = level - lower
        left = PRESETS[lower]
        right = PRESETS[lower + 1]
        def number(a: float, b: float) -> float:
            return a + (b - a) * fraction
        strictness = left.sandbox_verification_strictness if fraction < .5 else right.sandbox_verification_strictness
        judge = left.judge_strictness if fraction < .5 else right.judge_strictness
        return DialParams(number(left.counterexample_branch_budget, right.counterexample_branch_budget), number(left.mutation_rate, right.mutation_rate), number(left.invariant_proposal_threshold, right.invariant_proposal_threshold), strictness, number(left.ricci_prune_threshold, right.ricci_prune_threshold), round(number(left.mwn_cycle_audit_frequency, right.mwn_cycle_audit_frequency)), round(number(left.lempo_bond_cap, right.lempo_bond_cap)), judge, round(number(left.promotion_threshold, right.promotion_threshold)))
