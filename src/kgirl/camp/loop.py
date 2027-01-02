"""The compression loop. One step, for a batch of independent worlds:

    z = Wᵀx            compress          r = x − x̂                      the miss
    x̂ = W z            express           R = 1 − ‖r‖² / ‖x‖²            coherence
    W ← orth(W + η r zᵀ / ‖x‖²)          learn from the miss (Oja / online PCA)
    x ← 0.7x + 0.3 tanh(g M x + c x̂)     the world answers

With depth > 1, level l+1 receives level l's miss as its input and learns by the same rule.
With self_gain > 0 the loop keeps p, a forecast of its own miss, and learns faster when it is surprised:

    s = [miss − p]₊      η_t = η (1 + self_gain · s)      p ← p + self_rate (miss − p)

Noise and worlds come from ChaosRNG, the repository's rule. Cost per step: O(S (n² + L n k²)).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kgirl.evolve.chaos import ChaosRNG


@dataclass(frozen=True)
class CampParams:
    n: int = 64  # world size
    k: int = 9  # code size per level (chosen by hand)
    depth: int = 1
    eta: float = 0.02
    gain: float = 3.2  # g
    feedback: float = 0.2  # c
    motion: float = 1e-6  # size of the first motion
    noise: float = 0.0
    learn: bool = True
    self_gain: float = 0.0
    self_rate: float = 0.01

    def check(self) -> "CampParams":
        if not (
            0 < self.k <= self.n
            and self.depth >= 1
            and self.eta >= 0
            and self.noise >= 0
            and self.self_gain >= 0
            and 0 < self.self_rate <= 1
        ):
            raise ValueError(f"inadmissible parameters: {self}")
        return self


@dataclass(frozen=True)
class Trace:
    R: np.ndarray  # (steps, seeds, depth); nan where the input is exactly zero
    eta: np.ndarray  # (steps, seeds)
    x: np.ndarray | None  # (steps, seeds, n) when keep_x
    final_norm: np.ndarray  # (seeds,)


def _resolve_worlds(
    rng: ChaosRNG,
    seeds: int,
    n: int,
    swap: int | None,
    override: np.ndarray | None,
) -> np.ndarray:
    """Resolve before/after worlds without silently erasing a requested swap.

    A single-world override is the post-swap world when ``swap`` is set. With
    no swap it remains an always-on world, preserving the original behavior.
    Explicit two-world overrides always control both sides.
    """
    if override is None:
        return rng.normal((2, seeds, n, n)) / np.sqrt(n)

    override = np.asarray(override, dtype=np.float64)
    if override.shape == (n, n):
        if swap is None:
            return np.broadcast_to(override, (2, seeds, n, n)).copy()
        worlds = rng.normal((2, seeds, n, n)) / np.sqrt(n)
        worlds[1] = override
        return worlds
    if override.shape == (2, n, n):
        return np.broadcast_to(override[:, None, :, :], (2, seeds, n, n)).copy()
    if override.shape == (seeds, n, n):
        if swap is None:
            return np.broadcast_to(override[None, :, :, :], (2, seeds, n, n)).copy()
        worlds = rng.normal((2, seeds, n, n)) / np.sqrt(n)
        worlds[1] = override
        return worlds
    if override.shape == (2, seeds, n, n):
        return override.copy()
    raise ValueError(
        "M_override must have shape (n,n), (2,n,n), (seeds,n,n), or (2,seeds,n,n)"
    )


def run(
    p: CampParams,
    seeds: int = 20,
    steps: int = 6000,
    swap: int | None = None,
    seed: float = 0.4123,
    keep_x: bool = False,
    M_override: np.ndarray | None = None,
) -> Trace:
    """Run the loop, optionally using an ephemeral external world matrix.

    `M_override` accepts one world `(n, n)`, before/after worlds `(2, n, n)`,
    per-seed worlds `(seeds, n, n)`, or fully explicit worlds
    `(2, seeds, n, n)`. It is copied and never mutated.
    """
    p.check()
    rng = ChaosRNG(seed, lanes=4096)
    S, n = seeds, p.n
    worlds = _resolve_worlds(rng, S, n, swap, M_override)
    if not np.isfinite(worlds).all():
        raise ValueError("M_override must contain only finite values")
    W = [np.linalg.qr(rng.normal((S, n, p.k)))[0] for _ in range(p.depth)]
    x = p.motion * rng.normal((S, n))
    R = np.full((steps, S, p.depth), np.nan)
    etas = np.empty((steps, S))
    X = np.empty((steps, S, n)) if keep_x else None
    forecast = np.ones(S)
    for t in range(steps):
        M = worlds[1 if swap is not None and t >= swap else 0]
        if keep_x:
            X[t] = x
        level_in, expressed, eta = x, np.zeros_like(x), np.full(S, p.eta)
        for l in range(p.depth):
            z = np.einsum("sni,sn->si", W[l], level_in)
            xh = np.einsum("sni,si->sn", W[l], z)
            r = level_in - xh
            e = np.einsum("sn,sn->s", level_in, level_in)
            live = e > 0
            safe = np.where(live, e, 1.0)
            miss = np.einsum("sn,sn->s", r, r) / safe
            R[t, :, l] = np.where(live, 1.0 - miss, np.nan)
            if l == 0 and p.self_gain > 0:
                eta = p.eta * (1.0 + p.self_gain * np.maximum(0.0, miss - forecast))
                forecast = forecast + p.self_rate * (miss - forecast)
            if p.learn and live.any():
                W[l] = np.linalg.qr(
                    W[l] + np.einsum("s,sn,si->sni", eta / safe * live, r, z)
                )[0]
            expressed = expressed + xh
            level_in = r
        etas[t] = eta
        x = 0.7 * x + 0.3 * np.tanh(
            p.gain * np.einsum("sij,sj->si", M, x) + p.feedback * expressed
        )
        if p.noise:
            x = x + p.noise * rng.normal((S, n))
    return Trace(R, etas, X, np.linalg.norm(x, axis=1))


def participation(x: np.ndarray) -> float:
    """Effective dimension (Σλ)² / Σλ² of the covariance of x, shape (steps, n)."""
    lam = np.linalg.eigvalsh(np.cov(x.T))
    return float(lam.sum() ** 2 / (lam**2).sum())
