from dataclasses import dataclass
from collections.abc import Mapping

from .mutators import mutate


@dataclass(frozen=True)
class Witness:
    action: dict[str, object]
    reason: str


@dataclass(frozen=True)
class CounterexampleReport:
    episodes: int
    witnesses: tuple[Witness, ...]


class CounterexampleBranch:
    def search(self, predicate: object, seed_action: Mapping[str, object], episodes: int = 8, mutation_rate: float = 1.0) -> CounterexampleReport:
        witnesses: list[Witness] = []
        try:
            seed_passes = bool(predicate(seed_action)) if callable(predicate) else True
        except Exception:
            seed_passes = False
        if not seed_passes:
            witnesses.append(Witness(dict(seed_action), "seed action violates predicate"))
            return CounterexampleReport(episodes, tuple(witnesses))
        for episode in range(max(0, episodes)):
            candidate = mutate(seed_action, f"{episode}:{seed_action}", mutation_rate)
            try:
                passes = bool(predicate(candidate)) if callable(predicate) else True
            except Exception:
                passes = False
            if not passes:
                witnesses.append(Witness(candidate, "predicate violated by deterministic mutation"))
                break
        return CounterexampleReport(episodes, tuple(witnesses))

    run = search
