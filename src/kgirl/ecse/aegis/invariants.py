from dataclasses import dataclass
from enum import Enum


class InvariantState(str, Enum):
    PROPOSED = "PROPOSED"
    FORMALIZED = "FORMALIZED"
    SANDBOXED = "SANDBOXED"
    PROVISIONAL = "PROVISIONAL"
    ENFORCED = "ENFORCED"
    DEPRECATED = "DEPRECATED"


@dataclass
class Invariant:
    id: str
    state: InvariantState = InvariantState.PROPOSED
    spec_dafny: str = ""
    spec_smt: str = ""
    bond_operator: object | None = None
    witnessed_violations: int = 0
    false_positive_rate: float = 0.0
    version_hash: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.state, str):
            self.state = InvariantState(self.state)

    def valid_machine_spec(self) -> bool:
        return bool(self.spec_dafny.strip() and self.spec_smt.strip() and self.version_hash)

    def transition(self, target: InvariantState) -> None:
        allowed = {
            InvariantState.PROPOSED: {InvariantState.FORMALIZED},
            InvariantState.FORMALIZED: {InvariantState.SANDBOXED},
            InvariantState.SANDBOXED: {InvariantState.PROVISIONAL, InvariantState.DEPRECATED},
            InvariantState.PROVISIONAL: {InvariantState.ENFORCED, InvariantState.SANDBOXED, InvariantState.DEPRECATED},
            InvariantState.ENFORCED: {InvariantState.PROVISIONAL, InvariantState.SANDBOXED, InvariantState.DEPRECATED},
            InvariantState.DEPRECATED: set(),
        }
        if target not in allowed[self.state]:
            raise ValueError(f"invalid invariant transition {self.state} -> {target}")
        self.state = target
