"""Recomputed Level 0 verification registry for EFL v2.0 (E01-E12).

Run from CLI:
    python -m kgirl.efl verify
    kgirl efl verify

Every check computes its claim from scratch with deterministic fractional-seed `kgirl.tauls.chaos`
(zero PRNG, zero torch, zero external files).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from ..tauls import chaos
from . import closure as cl
from . import coherence as coh
from . import law
from . import wake


@dataclass
class EFLCheck:
    id: str
    claim: str
    passed: bool
    detail: str


_CHECKS: List[Tuple[str, str, Callable[[], Tuple[bool, str]]]] = []


def _register(cid: str, claim: str):
    def wrap(fn: Callable[[], Tuple[bool, str]]):
        _CHECKS.append((cid, claim, fn))
        return fn
    return wrap


def _layered_normals(n: int, d: int, tag: str, seed: float = 0.4123) -> np.ndarray:
    s = chaos.stream_id("efl_verify", tag, n, d)
    return chaos.normal(n * d, seed=seed, stream=s).reshape(n, d)


def _sim_chain(n: int, d: int, *, skip: float = 0.0, cube_odd: bool = False, quad_link: bool = False, tag: str = "adj") -> np.ndarray:
    z = _layered_normals(n, d, tag)
    x = np.zeros((n, d), dtype=np.float64)
    x[:, 0] = z[:, 0]
    for k in range(1, d):
        prev = 0.85 * x[:, k - 1]
        if quad_link and k == 2:
            prev = 0.65 * x[:, k - 1] + 0.35 * (x[:, k - 1] ** 2 - 1.0)
        if skip != 0.0 and k >= 2:
            prev = prev + skip * x[:, k - 2]
        x[:, k] = prev + 0.45 * z[:, k]
    if cube_odd:
        std = np.std(x, axis=0, keepdims=True)
        u = x / np.maximum(std, 1e-12)
        for k in range(1, d, 2):
            u[:, k] = u[:, k] ** 3
        return u
    return x


@_register("E01", "Hutchinson dyadic operator contracts W_1 by exactly 1/2 to a unique fixed point")
def _e01():
    op = law.HutchinsonOperator.dyadic(0.7)
    bins = 512
    # Coarse-bin-aligned densities so one dyadic pushforward is exact on the 512-bin grid
    mu1 = np.full(bins, 1.0 / bins)
    mu2 = np.zeros(bins)
    mu2[:2] = 0.5
    d0 = law.wasserstein_1d(mu1, mu2)
    d1 = law.wasserstein_1d(op.apply(mu1), op.apply(mu2))
    ratio = d1 / d0
    fp, hist = op.fixed_point(bins=bins, steps=30, tol=1e-12)
    fp_err = law.wasserstein_1d(fp, op.apply(fp))
    ok = abs(ratio - 0.5) < 1e-14 and fp_err < 1e-11
    return ok, f"W_1 contraction ratio={ratio:.15f} (exact 0.5), fixed-point residual={fp_err:.2e} in {len(hist)} steps"


@_register("E02", "Fractal dimension D = log(b)/log(lambda) is nontrivial when b and lambda vary independently")
def _e02():
    cantor = law.HutchinsonOperator.cantor(0.5)
    d_cantor = cantor.similarity_dimension
    exact = math.log(2.0) / math.log(3.0)
    spec = law.renyi_spectrum((0.7, 0.3), scale=2.0, qs=(0.0, 1.0, 2.0))
    ok = abs(d_cantor - exact) < 1e-15 and spec[0.0] > spec[1.0] > spec[2.0] > 0.0
    return ok, f"Cantor D={d_cantor:.6f}; binomial(0.7) Renyi D0={spec[0.0]:.4f}, D1={spec[1.0]:.4f}, D2={spec[2.0]:.4f}"


@_register("E03", "Reflective observation adjunction satisfies exact counit, idempotence, and Beck-Chevalley")
def _e03():
    obs = law.ReflectiveObservation.block_coarse_grain(4)
    x = chaos.normal(64, seed=0.3141, stream=11)
    y = chaos.normal(16, seed=0.3141, stream=12)
    c_err = obs.counit_error(y)
    i_err = obs.idempotence_error(x)
    # Scaling by a constant factor commutes with block averaging
    bc_err = obs.beck_chevalley_error(x, lambda v: 0.5 * v, lambda v: 0.5 * v)
    ok = c_err < 1e-15 and i_err < 1e-15 and bc_err < 1e-15
    return ok, f"counit={c_err:.1e}, idempotence={i_err:.1e}, Beck-Chevalley={bc_err:.1e}"


@_register("E04", "Exact Gaussian-copula scale-Markov chain closes identically (D=0) and classifies adjacent_linear")
def _e04():
    cov = cl.chain_covariance(np.ones(6), np.array([0.9, 0.85, 0.8, 0.9, 0.85]))
    pop_d = cl.closure_defect(cov)
    x = _sim_chain(1200, 6, tag="e04_adj")
    rep = cl.analyze_layers(x, surrogates=80, seed=0.4123)
    ok = pop_d < 1e-14 and rep.classification == cl.ADJACENT_LINEAR and rep.mdl_chain_bits < rep.mdl_full_bits
    return ok, f"pop D={pop_d:.1e}, class={rep.classification}, MDL chain={rep.mdl_chain_bits:.1f} < full={rep.mdl_full_bits:.1f}"


@_register("E05", "Local 3-scale closure D_loc detects cancelling opposite-sign skip coupling (NEGSKIP repair)")
def _e05():
    x = _sim_chain(1600, 6, skip=-0.65, tag="e05_negskip")
    rep = cl.analyze_layers(x, surrogates=80, seed=0.4123)
    ok = rep.raw_local > rep.bands["raw_local"] and rep.ns_local > rep.bands["ns_local"] and rep.classification == cl.NON_ADJACENT_STRUCTURAL
    return ok, f"D_loc raw={rep.raw_local:.3f} (band {rep.bands['raw_local']:.3f}), ns={rep.ns_local:.3f} (band {rep.bands['ns_local']:.3f}), class={rep.classification}"


@_register("E06", "Self-calibrated normal-score band detects skip coupling under cubed monotone distortion (NLSKIP repair)")
def _e06():
    x = _sim_chain(1600, 6, skip=0.6, cube_odd=True, tag="e06_nlskip")
    rep = cl.analyze_layers(x, surrogates=80, seed=0.4123)
    ok = rep.ns_violates and rep.classification == cl.NON_ADJACENT_STRUCTURAL
    return ok, f"ns_local={rep.ns_local:.3f} vs self-calibrated band {rep.bands['ns_local']:.3f}, class={rep.classification}"


@_register("E07", "4-cell diagnostic separates monotone distortion and nonlinear adjacent copula (QUAD repair)")
def _e07():
    x_mono = _sim_chain(1600, 6, cube_odd=True, tag="e07_mono")
    r_mono = cl.analyze_layers(x_mono, surrogates=80, seed=0.4123)
    x_quad = _sim_chain(2400, 5, quad_link=True, tag="e07_quad")
    r_quad = cl.analyze_layers(x_quad, surrogates=80, seed=0.4123)
    ok = r_mono.classification == cl.MONOTONE_DISTORTION and r_quad.ns_violates and (not r_quad.raw_violates) and r_quad.classification == cl.NONLINEAR_COPULA
    return ok, f"monotone->{r_mono.classification}; quadratic-adjacent->{r_quad.classification} (raw_v={r_quad.raw_violates}, ns_v={r_quad.ns_violates})"


@_register("E08", "2D vortex charge resides in vorticity curl (winding +1), while unwrapped divergence is zero (B1 repair)")
def _e08():
    n = 16
    yy, xx = np.meshgrid(np.arange(n) - 7.5, np.arange(n) - 7.5, indexing="ij")
    theta = np.arctan2(yy, xx)
    curl = wake.vorticity_curl_2d(theta)
    core_charge = float(curl[7, 7])
    total_interior = float(curl[2:-2, 2:-2].sum())
    src = wake.mollified_vortex_source((n, n), dx=1.0, defects=[((7.5, 7.5), 1)], epsilon=1.5)
    ok = abs(core_charge - 1.0) < 1e-12 and abs(total_interior - 1.0) < 1e-12 and abs(float(src.sum()) - 1.0) < 1e-6
    return ok, f"plaquette winding={core_charge:.6f}, interior sum={total_interior:.6f}, mollified L^2 integral={float(src.sum()):.6f}"


@_register("E09", "Repaired coherence ODE preserves c in [0, 1] and converges to bounded equilibrium c* (B2 repair)")
def _e09():
    g2 = np.array([0.0, 1.0, 100.0, 1e8])
    c = np.ones_like(g2)
    c_star = wake.coherence_steady_state(g2, mu=1.0, gamma_c=2.0, epsilon=0.1)
    in_bounds = True
    for _ in range(500):
        c = wake.step_coherence(c, g2, dt=0.05, mu=1.0, gamma_c=2.0, epsilon=0.1)
        if np.any(c < 0.0) or np.any(c > 1.0):
            in_bounds = False
    err = float(np.max(np.abs(c - c_star)))
    ok = in_bounds and err < 1e-8 and float(c_star.min()) > 0.0 and float(c_star.max()) <= 1.0
    return ok, f"strictly in [0, 1]={in_bounds}, max |c - c*|={err:.2e}, c*_min={float(c_star.min()):.5f}"


@_register("E10", "Massive centered-damping wake scheme satisfies exact discrete energy balance & CFL (B4/B6/B8 repair)")
def _e10():
    n, dx, dt = 32, 0.5, 0.1
    x = np.arange(n) * dx
    w0 = np.sin(2.0 * math.pi * x / (n * dx))
    v0 = 0.2 * np.cos(4.0 * math.pi * x / (n * dx))
    res = wake.run_efl_wake(
        w0, v0, v=1.0, gamma=0.4, gamma_m=1.5, dx=dx, dt=dt, steps=80,
        force=lambda step, t: 0.3 * np.sin(2.0 * math.pi * x / (n * dx) + t),
    )
    unforced = wake.run_efl_wake(w0, v0, v=1.0, gamma=0.4, gamma_m=1.5, dx=dx, dt=dt, steps=80)
    monotone = bool(np.all(np.diff(unforced.energy) <= 1e-13))
    ok = res.stable and dt < res.cfl_dt_max and res.max_balance_error < 1e-13 and monotone
    return ok, f"max energy balance err={res.max_balance_error:.2e}, unforced monotone={monotone}, dt={dt}<cfl={res.cfl_dt_max:.3f}"


@_register("E11", "Exact 1D Yukawa steady wake and decoherence pulse limit beta/gamma (B7 repair)")
def _e11():
    t = np.linspace(0.0, 40.0, 2001)
    w_fast = wake.decoherence_pulse_exact(t, beta=1.5, gamma=0.75, sigma=3.0)
    w_slow = wake.decoherence_pulse_exact(t, beta=1.5, gamma=0.75, sigma=0.75)
    target = 1.5 / 0.75
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    yk = wake.steady_wake_1d(x, alpha_A=2.0, v=1.0, gamma_m=4.0)
    ok = (
        abs(float(w_fast[-1]) - target) < 1e-6
        and abs(float(w_slow[-1]) - target) < 1e-6
        and abs(float(yk[2]) - 0.5) < 1e-15
        and float(yk[0]) == float(yk[4]) < float(yk[2])
    )
    return ok, f"pulse limits=({float(w_fast[-1]):.6f}, {float(w_slow[-1]):.6f}) vs beta/gamma={target:.6f}; Yukawa peak={float(yk[2]):.4f}"


@_register("E12", "Repaired Kuramoto PC_res scores identical=1, orthogonal=0, antipodal=0 (V46 repair)")
def _e12():
    eye = np.eye(4)
    ident = np.tile(eye[0], (4, 1))
    anti = np.array([eye[0], -eye[0]])
    k_id = coh.kuramoto_coherence(ident)
    k_or = coh.kuramoto_coherence(eye)
    k_an = coh.kuramoto_coherence(anti)
    s_an = coh.spectral_coherence(anti)
    ok = abs(k_id - 1.0) < 1e-15 and abs(k_or) < 1e-15 and abs(k_an) < 1e-15 and abs(s_an - 1.0) < 1e-15
    return ok, f"Kuramoto: identical={k_id:.3f}, orthogonal={k_or:.3f}, antipodal={k_an:.3f}; spectral antipodal={s_an:.3f}"


def ids() -> List[str]:
    return [cid for cid, _, _ in _CHECKS]


def run_all(only: Optional[Sequence[str]] = None) -> List[EFLCheck]:
    want = set(only) if only else None
    out: List[EFLCheck] = []
    for cid, claim, fn in _CHECKS:
        if want is not None and cid not in want:
            continue
        try:
            passed, detail = fn()
        except Exception as exc:
            passed, detail = False, f"raised {type(exc).__name__}: {exc}"
        out.append(EFLCheck(cid, claim, bool(passed), detail))
    return out


def render(results: Sequence[EFLCheck]) -> str:
    lines = [f"{'PASS' if r.passed else 'FAIL'}  {r.id}  {r.claim}\n      {r.detail}" for r in results]
    n_pass = sum(1 for r in results if r.passed)
    lines.append(f"\nEFL v2.0 L0 verification: {n_pass} of {len(results)} checks pass")
    return "\n".join(lines)
