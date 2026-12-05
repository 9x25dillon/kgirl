from hashlib import sha256

from ..aegis.invariants import Invariant, InvariantState


def promote(invariant: Invariant) -> Invariant:
    if invariant.witnessed_violations < 1:
        raise ValueError("FLOOR-3: promotion requires a witnessed violation")
    if not invariant.valid_machine_spec():
        raise ValueError("FLOOR-5: enforced invariant requires machine-checkable specs")
    if invariant.state is InvariantState.PROVISIONAL:
        invariant.transition(InvariantState.ENFORCED)
    elif invariant.state is not InvariantState.ENFORCED:
        raise ValueError("promotion requires a provisional invariant")
    return invariant


def demote(invariant: Invariant) -> Invariant:
    invariant.version_hash = sha256((invariant.version_hash + ":demoted").encode()).hexdigest()
    if invariant.false_positive_rate > .30:
        invariant.state = InvariantState.SANDBOXED
    elif invariant.false_positive_rate > .15:
        invariant.state = InvariantState.PROVISIONAL
    return invariant


def deprecate(invariant: Invariant) -> Invariant:
    if invariant.state is not InvariantState.DEPRECATED:
        invariant.transition(InvariantState.DEPRECATED)
    return invariant
