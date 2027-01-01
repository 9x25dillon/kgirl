from dataclasses import dataclass, field

from ..aegis.compiler import FormalCompiler
from ..aegis.invariants import Invariant, InvariantState
from ..counterexample.branch import CounterexampleBranch
from .promotion import demote, promote


@dataclass
class EvolutionLoop:
    compiler: FormalCompiler = field(default_factory=FormalCompiler)
    branch: CounterexampleBranch = field(default_factory=CounterexampleBranch)
    invariants: list[Invariant] = field(default_factory=list)

    def propose(self, identifier: str, candidate: str, operator: object) -> Invariant:
        invariant = Invariant(identifier, bond_operator=operator)
        invariant._candidate = candidate
        self.invariants.append(invariant)
        return invariant

    def formalize(self, invariant: Invariant) -> Invariant:
        spec = self.compiler.compile(getattr(invariant, "_candidate", invariant.id))
        invariant.spec_dafny, invariant.spec_smt, invariant.version_hash = spec.dafny, spec.smt, spec.version_hash
        invariant.transition(InvariantState.FORMALIZED)
        return invariant

    def sandbox(self, invariant: Invariant, action: dict[str, object]) -> Invariant:
        invariant.transition(InvariantState.SANDBOXED)
        report = self.branch.search(invariant.bond_operator, action)
        invariant.witnessed_violations += len(report.witnesses)
        return invariant

    def promote(self, invariant: Invariant) -> Invariant:
        invariant.transition(InvariantState.PROVISIONAL)
        return promote(invariant)

    def monitor(self, invariant: Invariant, false_positives: int, observations: int) -> Invariant:
        invariant.false_positive_rate = false_positives / observations if observations else 0.0
        if invariant.false_positive_rate > .15:
            demote(invariant)
        return invariant
