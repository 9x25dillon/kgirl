from dataclasses import dataclass


@dataclass(frozen=True)
class SafetyFloor:
    abort_on_flag: str = "hard"
    commit_gate_verification: str = "strict"
    promotion_requires_witnessed_violation: int = 1
    physical_prompt_tokens: int = 8192


@dataclass(frozen=True)
class DialParams:
    counterexample_branch_budget: float
    mutation_rate: float
    invariant_proposal_threshold: float
    sandbox_verification_strictness: str
    ricci_prune_threshold: float
    mwn_cycle_audit_frequency: int
    lempo_bond_cap: int
    judge_strictness: str
    promotion_threshold: int


FLOOR = SafetyFloor()
