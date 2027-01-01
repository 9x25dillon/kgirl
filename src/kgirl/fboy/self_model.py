"""Concrete fixed-point self-model ``E`` with idempotent observation operator ``P``.

Design contracts:
- External data can NEVER mutate ``E`` directly (attempts raise ``SelfModelViolationError``).
- Only the idempotent observation operator ``P`` updates ``E``.
- ``P(x) = Q @ (Q.T @ x)`` onto a fixed orthonormal summary subspace ``Q`` (deterministic
  ``ChaosRNG`` + QR), bounded smoothly inside the unit-scaled ball only if needed. Because ``Q.T @ Q = I``,
  ``P(P(x)) == P(x)`` holds identically up to floating-point precision (~1e-15).
- The fixed-point report is explicitly tagged ``"tautology": True`` — it is a mathematical
  consequence of constructing ``P`` to be idempotent, never a discovery.
- Nested multi-scale endofunctor ``V(E)`` (F6) is deferred; ``v_flat(E) == E`` is provided as
  a typed identity placeholder only.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from kgirl.tauls import chaos

from . import DeferredPhaseError, SelfModelViolationError


def build_orthonormal_basis(dim_in: int, dim_subspace: int, seed: float = 0.271828) -> np.ndarray:
    """Build a deterministic ``(dim_in, dim_subspace)`` orthonormal matrix via ChaosRNG + QR."""
    if dim_subspace < 1 or dim_subspace > dim_in:
        raise ValueError(f"need 1 <= dim_subspace ({dim_subspace}) <= dim_in ({dim_in})")
    raw = chaos.normal(dim_in * dim_subspace, seed, chaos.stream_id("fboy", "self_model_Q")).reshape(
        dim_in, dim_subspace
    )
    q, _ = np.linalg.qr(raw, mode="reduced")
    return q.astype(np.float64)


@dataclass(frozen=True)
class SelfModelReport:
    """Read-only report emitted by the self-model."""

    address_digits: tuple[int, ...]
    address_weights: tuple[float, ...]
    residual_dimension_delta: float
    coherence_product: float
    state_digest: str
    statement: str
    tautology: bool = True  # Explicitly logged as tautology (P is idempotent by construction).

    def as_dict(self) -> dict[str, Any]:
        return {
            "address_digits": list(self.address_digits),
            "address_weights": [round(float(x), 6) for x in self.address_weights],
            "residual_dimension_delta": round(float(self.residual_dimension_delta), 6),
            "coherence_product": round(float(self.coherence_product), 6),
            "state_digest": self.state_digest,
            "statement": self.statement,
            "tautology": self.tautology,
        }


class ObservationOperatorP:
    """Concrete idempotent projection operator ``P(x) = Q @ (Q.T @ x)``."""

    def __init__(self, dim_in: int, dim_subspace: int = 4, *, seed: float = 0.271828):
        self.dim_in = dim_in
        self.dim_subspace = dim_subspace
        self.Q = build_orthonormal_basis(dim_in, dim_subspace, seed=seed)

    def __call__(self, state: np.ndarray) -> np.ndarray:
        v = np.asarray(state, dtype=np.float64).reshape(self.dim_in)
        return self.Q @ (self.Q.T @ v)

    def idempotency_gap(self, state: np.ndarray) -> float:
        p1 = self(state)
        p2 = self(p1)
        return float(np.linalg.norm(p2 - p1))


class SelfModel:
    """Explicit read-only fixed-point self-model updated exclusively through ``P``."""

    def __init__(
        self,
        operator_p: ObservationOperatorP,
        *,
        initial_address: tuple[int, ...] = (0,),
        initial_weights: tuple[float, ...] = (1.0, 0.0, 0.0),
    ):
        self.P = operator_p
        self._state: np.ndarray = np.zeros(operator_p.dim_in, dtype=np.float64)
        self._address_digits: tuple[int, ...] = tuple(initial_address)
        self._address_weights: tuple[float, ...] = tuple(initial_weights)
        self._residual_delta: float = 0.0
        self._coherence_product: float = 1.0
        self._update_count: int = 0
        self._history_digests: list[str] = [self.state_digest()]

    @property
    def state(self) -> np.ndarray:
        """Read-only copy of internal self-model vector."""
        out = self._state.copy()
        out.setflags(write=False)
        return out

    def write_external(self, _value: np.ndarray) -> None:
        """Always rejected: external inputs may never directly mutate ``E``."""
        raise SelfModelViolationError("self-model E is read-only to external data; use apply_observation()")

    def state_digest(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self._state, dtype=np.float64).tobytes()).hexdigest()[:16]

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self._state.copy(),
            "address_digits": self._address_digits,
            "address_weights": self._address_weights,
            "residual_delta": self._residual_delta,
            "coherence_product": self._coherence_product,
            "update_count": self._update_count,
            "history_digests": list(self._history_digests),
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self._state = snap["state"].copy()
        self._address_digits = tuple(snap["address_digits"])
        self._address_weights = tuple(snap["address_weights"])
        self._residual_delta = float(snap["residual_delta"])
        self._coherence_product = float(snap["coherence_product"])
        self._update_count = int(snap["update_count"])
        self._history_digests = list(snap["history_digests"])

    def apply_observation(
        self,
        candidate_state: np.ndarray,
        *,
        address_digits: tuple[int, ...] | None = None,
        address_weights: tuple[float, ...] | None = None,
        residual_delta: float | None = None,
        coherence_product: float | None = None,
        tol: float = 1e-10,
        max_iters: int = 8,
    ) -> dict[str, Any]:
        """Apply ``P`` repeatedly until ``||P(E) - E||_2 <= tol`` (must converge in <= 2 iters)."""
        prev = self._state.copy()
        cur = np.asarray(candidate_state, dtype=np.float64).reshape(self.P.dim_in)
        iters = 0
        gap = float("inf")
        for it in range(1, max_iters + 1):
            nxt = self.P(cur)
            gap = float(np.linalg.norm(nxt - cur))
            cur = nxt
            iters = it
            if gap <= tol:
                break
        drift = float(np.linalg.norm(cur - prev))
        self._state = cur
        if address_digits is not None:
            self._address_digits = tuple(address_digits)
        if address_weights is not None:
            self._address_weights = tuple(address_weights)
        if residual_delta is not None:
            self._residual_delta = float(residual_delta)
        if coherence_product is not None:
            self._coherence_product = float(coherence_product)
        self._update_count += 1
        self._history_digests.append(self.state_digest())
        return {
            "converged": gap <= tol,
            "iterations": iters,
            "fixed_point_gap": gap,
            "drift_from_prev": drift,
            "idempotency_gap": self.P.idempotency_gap(cur),
            "tautology": True,
            "state_digest": self.state_digest(),
        }

    def report(self) -> SelfModelReport:
        return SelfModelReport(
            address_digits=self._address_digits,
            address_weights=self._address_weights,
            residual_dimension_delta=self._residual_delta,
            coherence_product=self._coherence_product,
            state_digest=self.state_digest(),
            statement="E equals the functional projection P(E) by construction (tautology, not discovery).",
            tautology=True,
        )

    def v_flat(self) -> "SelfModel":
        """Flat identity endofunctor placeholder; nested V(E) belongs to deferred F6."""
        return self

    def nest_scale_step(self) -> None:
        raise DeferredPhaseError("nested multi-scale FboY (F6 / non-trivial V(E)) is deferred until F1-F5 pass")
