"""EFL v2.0 Regularized Wake-Field Dynamics (Fixes all 8 audited defects B1-B8, Level 0).

Governing PDE on a periodic grid (d = 1 or 2):
    W_tt + gamma W_t - v^2 Delta W + gamma_m W = alpha Delta S + beta (1 - c) + Q_eps(x, t)
    S_t - D_S Delta S                          = sigma_S >= 0   (default gamma |W_t|^2)
    c_t                                        = mu (1 - c) - gamma_c c g_eps(x, t)

Repairs vs EFL v1.0:
  B1/B5: Defect sources come from regularized vorticity curl (nabla x nabla theta), not Delta theta,
         with smooth Gaussian mollifier cores Q_eps in L^2.
  B2:    Coherence c stays strictly in [0, 1] via exact exponential update on bounded g_eps.
  B3:    Single diffusivity D_S > 0 plus nonnegative entropy production sigma_S >= 0.
  B4/B6: Restoring mass gamma_m >= 0 matches the Lagrangian + Rayleigh dissipation and yields exact
         monotonic decay of unforced energy (or relative energy E[W - W_eq] under stationary F).
  B7:    Exact 1D Yukawa steady wake (needs gamma_m > 0) and exact decoherence pulse limit beta/gamma.
  B8:    2nd-order centered-damping discretization with exact staggered energy identity and
         damping-independent CFL stability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

Array = np.ndarray


def _laplacian(u: Array, dx: float) -> Array:
    out = -2.0 * u.ndim * u
    for ax in range(u.ndim):
        out = out + np.roll(u, 1, ax) + np.roll(u, -1, ax)
    return out / (dx * dx)


def _grad_dot(u: Array, w: Array, dx: float) -> float:
    s = 0.0
    for ax in range(u.ndim):
        s += float(((np.roll(u, -1, ax) - u) * (np.roll(w, -1, ax) - w)).sum())
    return s / (dx * dx) * (dx ** u.ndim)


def _wrap_angle(dtheta: Array) -> Array:
    return (dtheta + math.pi) % (2.0 * math.pi) - math.pi


def vorticity_curl_2d(theta: Array) -> Array:
    """Discrete plaquette circulation (curl of wrapped phase gradient) divided by 2*pi.
    Returns integer winding numbers n_k at each vortex plaquette (fixes B1)."""
    th = np.asarray(theta, dtype=np.float64)
    if th.ndim != 2:
        raise ValueError("vorticity_curl_2d requires a 2D phase array")
    dx_p = _wrap_angle(np.roll(th, -1, axis=1) - th)
    dy_p = _wrap_angle(np.roll(th, -1, axis=0) - th)
    circ = dx_p + np.roll(dy_p, -1, axis=1) - np.roll(dx_p, -1, axis=0) - dy_p
    return circ / (2.0 * math.pi)


def mollified_vortex_source(
    grid_shape: Tuple[int, ...],
    dx: float,
    defects: Sequence[Tuple[Sequence[float], int]],
    *,
    epsilon: float = 1.5,
    kappa_q: float = 1.0,
) -> Array:
    """Smooth L^2 vortex source Q_eps(x) = sum_k (kappa_q * n_k) * eta_eps(x - x_k) (fixes B5)."""
    if epsilon <= 0.0:
        raise ValueError("mollifier width epsilon must be > 0")
    axes = [np.arange(n, dtype=np.float64) * dx for n in grid_shape]
    mesh = np.meshgrid(*axes, indexing="ij")
    out = np.zeros(grid_shape, dtype=np.float64)
    vol = dx ** len(grid_shape)
    for pos, winding in defects:
        if len(pos) != len(grid_shape):
            raise ValueError("defect coordinate dimension mismatch")
        r2 = np.zeros(grid_shape, dtype=np.float64)
        for ax_idx, (coord, x0, n_pts) in enumerate(zip(mesh, pos, grid_shape)):
            L = n_pts * dx
            diff = ((coord - float(x0) + 0.5 * L) % L) - 0.5 * L
            r2 = r2 + diff * diff
        kernel = np.exp(-0.5 * r2 / (epsilon * epsilon))
        norm = float(kernel.sum()) * vol
        if norm > 0.0:
            out += (kappa_q * int(winding)) * (kernel / norm)
    return out


def coherence_steady_state(grad_theta_sq: Array, *, mu: float = 1.0, gamma_c: float = 1.0, epsilon: float = 0.25) -> Array:
    """Exact bounded equilibrium c*(x) = mu / (mu + gamma_c * g_eps(x)) in (0, 1] (Prop 4.2)."""
    g2 = np.maximum(np.asarray(grad_theta_sq, dtype=np.float64), 0.0)
    g_eps = g2 / (1.0 + (epsilon * epsilon) * g2)
    return mu / (mu + gamma_c * g_eps)


def step_coherence(
    c: Array,
    grad_theta_sq: Array,
    dt: float,
    *,
    mu: float = 1.0,
    gamma_c: float = 1.0,
    epsilon: float = 0.25,
) -> Array:
    """Exact exponential step for dc/dt = mu(1 - c) - gamma_c c g_eps.
    Preserves c in [0, 1] unconditionally for every dt > 0 (fixes B2)."""
    c_arr = np.asarray(c, dtype=np.float64)
    g2 = np.maximum(np.asarray(grad_theta_sq, dtype=np.float64), 0.0)
    g_eps = g2 / (1.0 + (epsilon * epsilon) * g2)
    rate = mu + gamma_c * g_eps
    c_eq = mu / rate
    return c_eq + (c_arr - c_eq) * np.exp(-rate * dt)


def step_entropy(
    S: Array,
    dt: float,
    dx: float,
    *,
    D_S: float = 0.1,
    production: Optional[Array] = None,
) -> Array:
    """Explicit step for dS/dt = D_S Delta S + sigma_S (sigma_S >= 0, fixes B3)."""
    s_arr = np.asarray(S, dtype=np.float64)
    prod = np.zeros_like(s_arr) if production is None else np.maximum(np.asarray(production, dtype=np.float64), 0.0)
    return s_arr + dt * (D_S * _laplacian(s_arr, dx) + prod)


def cfl_limit_massive(dx: float, v: float, gamma_m: float, d: int) -> float:
    """Maximum stable dt for the 2nd-order centered-damping massive wave scheme (independent of gamma)."""
    denom = (4.0 * d * v * v) / (dx * dx) + max(gamma_m, 0.0)
    return 2.0 / math.sqrt(denom) if denom > 0.0 else float("inf")


def steady_wake_1d(x: Array, *, alpha_A: float = 1.0, v: float = 1.0, gamma_m: float = 1.0) -> Array:
    """Exact 1D localized Yukawa steady wake for -v^2 W'' + gamma_m W = alpha_A delta(x) (Prop 4.5)."""
    if gamma_m <= 0.0 or v <= 0.0:
        raise ValueError("localized 1D steady wake requires v > 0 and gamma_m > 0")
    x_arr = np.asarray(x, dtype=np.float64)
    k = math.sqrt(gamma_m) / v
    return (alpha_A / (2.0 * v * math.sqrt(gamma_m))) * np.exp(-k * np.abs(x_arr))


def decoherence_pulse_exact(t: Array, *, beta: float = 1.0, gamma: float = 0.5, sigma: float = 2.0) -> Array:
    """Exact solution of W_tt + gamma W_t = beta sigma exp(-sigma t), W(0)=W_t(0)=0 (Prop 4.5).
    Approaches W(inf) = beta / gamma independent of sigma (correcting v1.0's beta*sigma/gamma)."""
    if gamma <= 0.0 or sigma <= 0.0:
        raise ValueError("gamma and sigma must be > 0")
    t_arr = np.asarray(t, dtype=np.float64)
    if abs(gamma - sigma) < 1e-10:
        return (beta / gamma) * (1.0 - (1.0 + gamma * t_arr) * np.exp(-gamma * t_arr))
    return (beta / gamma) * (1.0 - np.exp(-gamma * t_arr)) - (beta / (gamma - sigma)) * (
        np.exp(-sigma * t_arr) - np.exp(-gamma * t_arr)
    )


@dataclass
class WakeResult:
    W: Array
    energy: Array
    work: Array
    dissipated: Array
    max_balance_error: float
    stable: bool
    cfl_dt_max: float


def run_efl_wake(
    W0: Array,
    V0: Array,
    *,
    v: float = 1.0,
    gamma: float = 0.2,
    gamma_m: float = 1.0,
    dx: float = 0.5,
    dt: float = 0.1,
    steps: int = 100,
    force: Optional[Callable[[int, float], Array]] = None,
    blowup: float = 1e12,
) -> WakeResult:
    """Integrate the EFL v2.0 massive damped wave PDE with the 2nd-order centered-damping scheme."""
    w_init = np.asarray(W0, dtype=np.float64)
    v_init = np.asarray(V0, dtype=np.float64)
    d = w_init.ndim
    vol = dx ** d
    dt_max = cfl_limit_massive(dx, v, gamma_m, d)

    f0 = np.zeros_like(w_init) if force is None else np.asarray(force(0, 0.0), dtype=np.float64)
    wm = w_init.copy()
    w = wm + dt * v_init + 0.5 * dt * dt * (v * v * _laplacian(wm, dx) - gamma_m * wm - gamma * v_init + f0)

    def _energy(w_new: Array, w_old: Array) -> float:
        dp = (w_new - w_old) / dt
        return (
            0.5 * float((dp * dp).sum()) * vol
            + 0.5 * v * v * _grad_dot(w_new, w_old, dx)
            + 0.5 * gamma_m * float((w_new * w_old).sum()) * vol
        )

    a = 0.5 * gamma * dt
    energies = [_energy(w, wm)]
    works = [0.0]
    diss = [0.0]
    max_err = 0.0
    stable = True

    for n in range(1, steps):
        f_n = np.zeros_like(w) if force is None else np.asarray(force(n, n * dt), dtype=np.float64)
        rhs_op = v * v * _laplacian(w, dx) - gamma_m * w + f_n
        wp = (2.0 * w - (1.0 - a) * wm + dt * dt * rhs_op) / (1.0 + a)
        d0 = (wp - wm) / (2.0 * dt)
        dw = dt * float((f_n * d0).sum()) * vol
        dd = gamma * dt * float((d0 * d0).sum()) * vol
        e_new = _energy(wp, w)
        max_err = max(max_err, abs((e_new - energies[-1]) - (dw - dd)))
        energies.append(e_new)
        works.append(works[-1] + dw)
        diss.append(diss[-1] + dd)
        wm, w = w, wp
        m = float(np.abs(w).max())
        if not math.isfinite(m) or m > blowup:
            stable = False
            break

    return WakeResult(
        W=w,
        energy=np.asarray(energies, dtype=np.float64),
        work=np.asarray(works, dtype=np.float64),
        dissipated=np.asarray(diss, dtype=np.float64),
        max_balance_error=max_err,
        stable=stable,
        cfl_dt_max=dt_max,
    )
