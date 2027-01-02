"""EFL v2.0 Contractive Scale Emergence and Reflective Observation Adjunctions (Level 0).

Implements the repaired Section 2 of EFL v2.0:
  - Hutchinson contraction operator on probability measures over [0, 1] in Wasserstein-1 (W_1):
    exact Banach fixed point E = Phi(E) with contraction factor 1/lambda.
  - Independent branching/scale fractal dimension D = log(b) / log(lambda) and Renyi spectrum D_q.
  - Properly typed reflective observation adjunction (tau -| pi, counit tau o pi ~= Id),
    verifying idempotence (pi o tau)^2 = pi o tau and Beck-Chevalley naturality
    tau o Phi = Phi_obs o tau on concrete state spaces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Sequence, Tuple

import numpy as np

Array = np.ndarray


def wasserstein_1d(mu: Array, nu: Array) -> float:
    """Exact 1D Wasserstein-1 distance between piecewise-constant probability densities on a
    uniform partition of [0, 1]: exact integral int_0^1 |F_mu(x) - F_nu(x)| dx over the
    piecewise-linear CDF difference."""
    p = np.asarray(mu, dtype=np.float64)
    q = np.asarray(nu, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 1:
        raise ValueError("mu and nu must be 1D arrays of equal length")
    if p.size == 0:
        return 0.0
    p = p / float(p.sum())
    q = q / float(q.sum())
    d = np.concatenate([[0.0], np.cumsum(p - q)])
    a = d[:-1]
    b = d[1:]
    same = (a * b) >= 0.0
    abs_a = np.abs(a)
    abs_b = np.abs(b)
    area = np.where(same, 0.5 * (abs_a + abs_b), 0.5 * (a * a + b * b) / np.maximum(abs_a + abs_b, 1e-300))
    return float(area.sum() / p.size)


def fractal_dimension(branching: int, scale: float) -> float:
    """Exact similarity / box-counting dimension D = log(b) / log(lambda) for b disjoint
    self-similar copies scaled by 1/lambda (requires b >= 2 and lambda >= b)."""
    if branching < 2:
        raise ValueError("branching factor b must be >= 2")
    if scale <= 1.0 or scale < branching:
        raise ValueError("scale factor lambda must satisfy lambda >= b > 1 for disjoint copies")
    return math.log(float(branching)) / math.log(float(scale))


def renyi_spectrum(weights: Sequence[float], scale: float, qs: Sequence[float]) -> Dict[float, float]:
    """Exact Renyi multifractal dimension spectrum D_q for probability weights on disjoint
    contractions of factor 1/scale."""
    p = np.asarray(weights, dtype=np.float64)
    if p.ndim != 1 or p.size < 2 or np.any(p <= 0.0):
        raise ValueError("weights must be >= 2 strictly positive probabilities")
    if scale <= 1.0 or scale < p.size:
        raise ValueError("scale must satisfy scale >= len(weights) > 1")
    p = p / float(p.sum())
    log_lam = math.log(float(scale))
    out: Dict[float, float] = {}
    for q in qs:
        qf = float(q)
        if abs(qf - 1.0) < 1e-12:
            out[qf] = float(-(p * np.log(p)).sum() / log_lam)
        else:
            out[qf] = float(math.log(float((p ** qf).sum())) / ((1.0 - qf) * log_lam))
    return out


@dataclass(frozen=True)
class HutchinsonOperator:
    """Self-similar Hutchinson operator on [0, 1] discretized on an N-bin uniform grid.

    Maps a probability measure mu to (Phi mu)(A) = sum_i p_i mu(f_i^{-1}(A)), where
    f_i(x) = (x + offsets[i]) / scale are disjoint contractions of ratio 1/scale.
    """

    weights: Tuple[float, ...]
    scale: float
    offsets: Tuple[float, ...]

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=np.float64)
        if w.ndim != 1 or w.size < 2 or np.any(w <= 0.0):
            raise ValueError("need at least 2 positive weights")
        if abs(float(w.sum()) - 1.0) > 1e-9:
            raise ValueError("weights must sum to 1")
        if len(self.offsets) != len(self.weights):
            raise ValueError("offsets and weights must have equal length")
        if self.scale < len(self.weights) or self.scale <= 1.0:
            raise ValueError("scale must be >= number of branches and > 1")
        for off in self.offsets:
            if off < 0.0 or (off + 1.0) / self.scale > 1.0 + 1e-12:
                raise ValueError(f"branch offset {off} maps outside [0, 1]")

    @classmethod
    def dyadic(cls, p: float = 0.7) -> "HutchinsonOperator":
        """Canonical dyadic binomial cascade (b=2, lambda=2, W_1 contraction = 1/2)."""
        if not (0.0 < p < 1.0):
            raise ValueError("p must be in (0, 1)")
        return cls(weights=(p, 1.0 - p), scale=2.0, offsets=(0.0, 1.0))

    @classmethod
    def cantor(cls, p: float = 0.5) -> "HutchinsonOperator":
        """Middle-thirds Cantor operator (b=2, lambda=3, D = log(2)/log(3) ~= 0.6309)."""
        if not (0.0 < p < 1.0):
            raise ValueError("p must be in (0, 1)")
        return cls(weights=(p, 1.0 - p), scale=3.0, offsets=(0.0, 2.0))

    @property
    def contraction_factor(self) -> float:
        return 1.0 / float(self.scale)

    @property
    def similarity_dimension(self) -> float:
        return fractal_dimension(len(self.weights), self.scale)

    def apply(self, mu: Array) -> Array:
        """Apply Phi to a 1D grid measure mu (exact mass pushforward across subintervals)."""
        p_in = np.asarray(mu, dtype=np.float64)
        n = p_in.size
        p_in = p_in / float(p_in.sum())
        out = np.zeros(n, dtype=np.float64)
        # Exact bin-overlap pushforward: bin j covers [j/n, (j+1)/n] -> [(j/n + off)/s, ((j+1)/n + off)/s]
        edges_lo = np.arange(n, dtype=np.float64) / n
        edges_hi = (np.arange(n, dtype=np.float64) + 1.0) / n
        for weight, off in zip(self.weights, self.offsets):
            lo = ((edges_lo + off) / self.scale) * n
            hi = ((edges_hi + off) / self.scale) * n
            # Vectorized allocation onto integer target bins
            k_lo = np.floor(lo).astype(np.int64)
            k_hi = np.minimum(np.floor(hi - 1e-15).astype(np.int64), n - 1)
            span = hi - lo
            same = k_lo == k_hi
            np.add.at(out, np.clip(k_lo[same], 0, n - 1), weight * p_in[same])
            if not np.all(same):
                for j in np.flatnonzero(~same):
                    a, b = float(lo[j]), float(hi[j])
                    mass = weight * float(p_in[j])
                    s_j = float(span[j])
                    for k in range(max(0, int(k_lo[j])), min(n - 1, int(k_hi[j])) + 1):
                        ov = min(b, k + 1.0) - max(a, float(k))
                        if ov > 0.0:
                            out[k] += mass * (ov / s_j)
        total = float(out.sum())
        return out / total if total > 0.0 else out

    def fixed_point(self, bins: int = 1024, steps: int = 40, tol: float = 1e-12) -> Tuple[Array, list[float]]:
        """Iterate Phi from the uniform measure until W_1 convergence; returns (E, w1_history)."""
        mu = np.full(bins, 1.0 / bins, dtype=np.float64)
        history: list[float] = []
        for _ in range(steps):
            nxt = self.apply(mu)
            dist = wasserstein_1d(mu, nxt)
            history.append(dist)
            mu = nxt
            if dist < tol:
                break
        return mu, history


@dataclass(frozen=True)
class ReflectiveObservation:
    """Properly typed reflective observation adjunction tau -| pi between latent space S
    and observable space S_obs.

    - tau: S -> S_obs (observation / coarse-graining)
    - pi:  S_obs -> S (canonical minimal lift / reconstruction)
    Satisfies counit tau(pi(y)) = y, which forces idempotence (pi o tau)^2 = pi o tau.
    """

    tau: Callable[[Array], Array]
    pi: Callable[[Array], Array]

    def reconstruct(self, x: Array) -> Array:
        """Apply the idempotent observation-reconstruction monad T = pi o tau."""
        return self.pi(self.tau(x))

    def counit_error(self, y: Array) -> float:
        """||tau(pi(y)) - y||_inf: 0 iff counit epsilon: tau o pi -> Id is exact."""
        y_arr = np.asarray(y, dtype=np.float64)
        return float(np.max(np.abs(self.tau(self.pi(y_arr)) - y_arr)))

    def idempotence_error(self, x: Array) -> float:
        """||T(T(x)) - T(x)||_inf: 0 iff observation-reconstruction is path-independent."""
        tx = self.reconstruct(np.asarray(x, dtype=np.float64))
        ttx = self.reconstruct(tx)
        return float(np.max(np.abs(ttx - tx)))

    def beck_chevalley_error(
        self,
        x: Array,
        phi: Callable[[Array], Array],
        phi_obs: Callable[[Array], Array],
    ) -> float:
        """||tau(Phi(x)) - Phi_obs(tau(x))||_inf: measures scale-observation commutativity."""
        x_arr = np.asarray(x, dtype=np.float64)
        lhs = self.tau(phi(x_arr))
        rhs = phi_obs(self.tau(x_arr))
        return float(np.max(np.abs(lhs - rhs)))

    @classmethod
    def block_coarse_grain(cls, factor: int) -> "ReflectiveObservation":
        """Canonical reflective adjunction: tau averages blocks of length `factor`,
        pi lifts each observable bin uniformly across its block."""
        if factor < 2:
            raise ValueError("coarse-graining factor must be >= 2")

        def _tau(x: Array) -> Array:
            arr = np.asarray(x, dtype=np.float64)
            if arr.size % factor != 0:
                raise ValueError(f"vector length {arr.size} not divisible by factor {factor}")
            return arr.reshape(-1, factor).mean(axis=1)

        def _pi(y: Array) -> Array:
            arr = np.asarray(y, dtype=np.float64)
            return np.repeat(arr, factor)

        return cls(tau=_tau, pi=_pi)
