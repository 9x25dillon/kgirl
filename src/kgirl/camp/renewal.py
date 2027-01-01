"""Renewal law  Ṙ = α(1 − R) − γR,  its rival, and its exact link to the Life Equation.

The Life Equation's organization term is  Ȯ = aFC(1 − O) − b(D + ‖ε‖²)O.  Put
    α = aFC        γ = b(D + ‖ε‖²)
and it is the renewal law, term for term (Level 0 algebra). The rates move with F, C, D and ε, so the
closed form below holds exactly over one step with rates frozen, and only approximately over many.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def renew(R: float, alpha: float, gamma: float, dt: float = 1.0) -> float:
    """Exact solution of the renewal law after dt with constant rates."""
    s = alpha + gamma
    if s == 0:
        return R
    target = alpha / s
    return target + (R - target) * math.exp(-s * dt)


def life_rates(
    a: float, b: float, F: float, C: float, D: float, err2: float
) -> tuple[float, float]:
    return a * F * C, b * (D + err2)


SHAPES = {"renewal": lambda u: np.exp(-u), "hyperbolic": lambda u: 1.0 / (1.0 + u)}


@dataclass(frozen=True)
class Fit:
    shape: str
    end: float  # value as t → ∞
    drop: float  # start − end (negative for a recovery)
    rate: float
    r2: float

    def __call__(self, t: np.ndarray) -> np.ndarray:
        return self.end + self.drop * SHAPES[self.shape](self.rate * t)

    @property
    def alpha(self) -> float:
        return self.rate * self.end

    @property
    def gamma(self) -> float:
        return self.rate * (1.0 - self.end)


def fit(y: np.ndarray, shape: str = "renewal", grid: int = 600) -> Fit:
    """Least squares: linear in (end, drop), log-grid search in rate. Both shapes have three parameters."""
    t = np.arange(len(y), dtype=float)
    best = None
    for rate in np.geomspace(0.1 / len(y), 1.0, grid):
        g = SHAPES[shape](rate * t)
        gc, yc = g - g.mean(), y - y.mean()
        drop = float(gc @ yc / (gc @ gc))
        sse = float(((yc - drop * gc) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, float(y.mean() - drop * g.mean()), drop, float(rate))
    sse, end, drop, rate = best
    return Fit(shape, end, drop, rate, 1.0 - sse / float(((y - y.mean()) ** 2).sum()))
