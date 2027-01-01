"""Measured cost proxies and the declared-cost fail-closed check (L0)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

from .tags import canonical_bytes


@dataclass(frozen=True, init=False)
class Cost:
    reversible_flops: float = 0.0
    irreversible_flops: float = 0.0
    entropy_delta_nats: float = 0.0
    wall_clock_ms: float = 0.0
    measured: bool = False
    declared_irreversible: float | None = None
    evidence: str = "L0"

    def __init__(
        self,
        reversible_flops: float = 0.0,
        irreversible_flops: float = 0.0,
        entropy_delta_nats: float = 0.0,
        wall_clock_ms: float = 0.0,
        measured: bool = False,
        declared_irreversible: float | None = None,
        evidence: str = "L0",
        *,
        reversible: float | None = None,
        irreversible: float | None = None,
        entropy_delta: float | None = None,
        wall_clock: float | None = None,
    ) -> None:
        """Accept both the v2 field names and the compact proposal aliases."""

        object.__setattr__(
            self,
            "reversible_flops",
            reversible_flops if reversible is None else reversible,
        )
        object.__setattr__(
            self,
            "irreversible_flops",
            irreversible_flops if irreversible is None else irreversible,
        )
        object.__setattr__(
            self,
            "entropy_delta_nats",
            entropy_delta_nats if entropy_delta is None else entropy_delta,
        )
        object.__setattr__(
            self, "wall_clock_ms", wall_clock_ms if wall_clock is None else wall_clock
        )
        object.__setattr__(self, "measured", measured)
        object.__setattr__(self, "declared_irreversible", declared_irreversible)
        object.__setattr__(self, "evidence", evidence)

    @property
    def reversible(self) -> float:
        return self.reversible_flops

    @property
    def irreversible(self) -> float:
        return self.irreversible_flops

    @property
    def entropy_delta(self) -> float:
        return self.entropy_delta_nats

    @property
    def irreversible_charge(self) -> float:
        """Charged amount; entropy increases add a binary-information proxy (L0)."""

        return max(0.0, self.irreversible_flops) + max(
            0.0, self.entropy_delta_nats
        ) / math.log(2.0)

    @property
    def irreversible_cost(self) -> float:
        return self.irreversible_charge

    def to_dict(self) -> dict[str, Any]:
        return {
            "reversible_flops": self.reversible_flops,
            "irreversible_flops": self.irreversible_flops,
            "entropy_delta_nats": self.entropy_delta_nats,
            "wall_clock_ms": self.wall_clock_ms,
            "measured": self.measured,
            "declared_irreversible": self.declared_irreversible,
            "irreversible_charge": self.irreversible_charge,
            "evidence": self.evidence,
        }


def _entropy_nats(raw: bytes) -> float:
    if not raw:
        return 0.0
    counts = [0] * 256
    for byte in raw:
        counts[byte] += 1
    n = float(len(raw))
    return -sum((count / n) * math.log(count / n) for count in counts if count)


def measure_energy(
    original: Any, transformed: Any, declared: Cost, started_ns: int | None = None
) -> Cost:
    """Measure a deterministic FLOP/entropy proxy plus wall time (L0).

    Python cannot measure joules portably.  The irreversible component is an
    explicitly named computational proxy.  A non-zero declaration is a floor;
    if the measured proxy exceeds it by more than tolerance, the caller refuses
    to enter the atomic section.
    """

    started_ns = time.perf_counter_ns() if started_ns is None else started_ns
    left = canonical_bytes(original)
    right = canonical_bytes(transformed)
    flops = float(max(1, (len(left) + len(right)) * 4))
    entropy_delta = _entropy_nats(right) - _entropy_nats(left)
    proxy = max(0.001 * flops, max(0.0, entropy_delta))
    irreversible = (
        max(0.0, declared.irreversible_flops, proxy)
        if declared.irreversible_flops > 0
        else 0.0
    )
    return Cost(
        reversible_flops=max(0.0, flops - irreversible),
        irreversible_flops=irreversible,
        entropy_delta_nats=entropy_delta,
        wall_clock_ms=max(0.0, (time.perf_counter_ns() - started_ns) / 1_000_000.0),
        measured=True,
        declared_irreversible=declared.irreversible_flops,
    )


def cost_mismatch(declared: Cost, measured: Cost, tolerance: float = 0.10) -> bool:
    """Return true when measured and declared irreversible FLOPs differ by >10% (L0)."""

    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    expected = max(0.0, declared.irreversible_flops)
    observed = max(0.0, measured.irreversible_flops)
    if expected == 0.0:
        return observed > 0.0
    return abs(observed - expected) / expected > tolerance
