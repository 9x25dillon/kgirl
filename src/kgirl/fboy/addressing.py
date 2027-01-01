"""F2: Base-3 addressing over the three permanent corner adapters.

Every address maps a digit sequence ``a = (a_0, a_1, ...)`` with ``a_k in {0, 1, 2}``
to a convex combination of the three corners:
    w_raw = sum_{k=1..m} 2^(-k) * e_{a_k}

Renormalisation policy on finite depth or digit zeroing (Open Question #4):
- Because a finite sum ``sum_{k=1..m} 2^(-k) = 1 - 2^(-m) < 1``, and dropping/zeroing a
  digit further lowers ``sum(w_raw)``, ``Address`` explicitly renormalises remaining
  non-zero weights to sum 1 (``w = w_raw / sum(w_raw)``) and records ``raw_mass`` so callers
  always observe the exact magnitude drop before renormalisation.
- Hot-switching a mode is strictly a 3-scalar write (24 bytes in float64 per adapted layer);
  working memory (``KVCache``) is never modified.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from . import AddressError, BasinViolationError

CORNER_NAMES: tuple[str, str, str] = (
    "corner_0_execution",
    "corner_1_modelling",
    "corner_2_self_observation",
)


@dataclass(frozen=True)
class Address:
    """Convex mixture address over the three permanent corners."""

    digits: tuple[int, ...]
    weights: tuple[float, float, float]
    raw_mass: float
    pruned_indices: tuple[int, ...] = ()

    @property
    def effective_depth(self) -> int:
        return sum(1 for d in self.digits if d in (0, 1, 2))

    @classmethod
    def from_digits(cls, digits: Sequence[int], *, renormalise: bool = True) -> "Address":
        ds = tuple(int(d) for d in digits)
        if not ds:
            raise AddressError("address digit sequence must be non-empty")
        w = np.zeros(3, dtype=np.float64)
        for k, d in enumerate(ds, start=1):
            if d not in (0, 1, 2):
                raise AddressError(f"invalid base-3 digit {d!r} at position {k - 1}; expected 0, 1, or 2")
            w[d] += 2.0 ** (-k)
        mass = float(w.sum())
        if mass <= 0.0:
            raise AddressError("address has zero weight mass")
        w_out = (w / mass) if renormalise else w
        return cls(digits=ds, weights=(float(w_out[0]), float(w_out[1]), float(w_out[2])), raw_mass=mass)

    @classmethod
    def corner(cls, index: int) -> "Address":
        if index not in (0, 1, 2):
            raise AddressError(f"corner index must be 0, 1, or 2; got {index!r}")
        w = [0.0, 0.0, 0.0]
        w[index] = 1.0
        return cls(digits=(index,), weights=(w[0], w[1], w[2]), raw_mass=1.0)

    def prune(self, drop_positions: Iterable[int], *, renormalise: bool = True) -> dict[str, Any]:
        """Drop/zero digits at ``drop_positions`` and report both renormalised and raw-mass drop."""
        drops = set(int(p) for p in drop_positions)
        w = np.zeros(3, dtype=np.float64)
        kept_digits: list[int] = []
        pruned: list[int] = []
        for idx, d in enumerate(self.digits):
            if idx in drops:
                pruned.append(idx)
                continue
            w[d] += 2.0 ** (-(idx + 1))
            kept_digits.append(d)
        raw_mass = float(w.sum())
        if raw_mass <= 0.0:
            # Explicit documented fallback when every digit is zeroed: uniform simplex centroid.
            w_renorm = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)
            fallback_used = True
        else:
            w_renorm = (w / raw_mass) if renormalise else w
            fallback_used = False
        new_addr = Address(
            digits=tuple(kept_digits),
            weights=(float(w_renorm[0]), float(w_renorm[1]), float(w_renorm[2])),
            raw_mass=raw_mass,
            pruned_indices=tuple(sorted(pruned)),
        )
        return {
            "address": new_addr,
            "raw_mass_before": self.raw_mass,
            "raw_mass_after": raw_mass,
            "magnitude_drop": self.raw_mass - raw_mass,
            "renormalised": renormalise,
            "fallback_uniform": fallback_used,
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "digits": list(self.digits),
            "weights": [round(x, 6) for x in self.weights],
            "raw_mass": round(self.raw_mass, 6),
            "effective_depth": self.effective_depth,
            "weight_sum": round(sum(self.weights), 9),
        }


def sample_simplex_addresses(n_steps: int = 5) -> list[Address]:
    """Deterministic grid of convex combinations spanning the three-corner 2D simplex."""
    out: list[Address] = []
    # Build reproducible digit-derived addresses plus exact lattice points.
    for i in range(n_steps + 1):
        for j in range(n_steps + 1 - i):
            k = n_steps - i - j
            w = (i / n_steps, j / n_steps, k / n_steps)
            dom = int(np.argmax(w))
            out.append(Address(digits=(dom,), weights=w, raw_mass=1.0))
    return out


def hot_swap_address(
    model,
    target: Address,
    *,
    verify_kv_cache=None,
) -> dict[str, Any]:
    """Switch active mode by writing strictly 3 scalars per adapted layer; preserve KV cache."""
    if abs(sum(target.weights) - 1.0) > 1e-6:
        raise BasinViolationError(f"target address weights must sum to 1.0; got {sum(target.weights):.6f}")
    kv_len_before = verify_kv_cache.seq_len if verify_kv_cache is not None else None
    kv_sig_before = verify_kv_cache.digest() if verify_kv_cache is not None else None

    t0 = time.perf_counter()
    n_layers = model.set_address(target.weights)
    swap_us = (time.perf_counter() - t0) * 1e6

    kv_len_after = verify_kv_cache.seq_len if verify_kv_cache is not None else None
    kv_sig_after = verify_kv_cache.digest() if verify_kv_cache is not None else None
    kv_preserved = (kv_len_before == kv_len_after) and (kv_sig_before == kv_sig_after)
    return {
        "target_weights": [round(x, 6) for x in target.weights],
        "adapted_layers": n_layers,
        "bytes_written": n_layers * 3 * 8,  # 3 float64 scalars per adapted layer
        "swap_latency_us": round(swap_us, 3),
        "kv_preserved": kv_preserved,
        "kv_seq_len": kv_len_after,
    }
