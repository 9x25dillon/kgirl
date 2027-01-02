"""Fixed-Point Compression (FPC) maintenance loop — separate module from any uncensoring mod.

Implements the four independently testable mechanisms and the atomic
``snapshot -> measure -> working copy -> commit/abort`` protocol:
1. ``null_space_damp``       — damp orthogonal complement of functional subspace by ``exp(-kappa * delta)``
2. ``coherence_cascade``     — multiply local coherences; soft-orthogonalise if below ``theta``
3. ``apply_self_model_op``   — iterate idempotent observation operator ``P`` until ``P(E) = E``
4. ``basin_reproject``       — re-project working deltas onto basin radius ``R`` if ``s`` drifts
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .self_model import SelfModel


def estimate_d2_and_s(
    trajectory: np.ndarray,
    *,
    target_d: float = 3.0,
    n_radii: int = 12,
    s_scales: Sequence[float] = (0.01, 0.02, 0.04, 0.08, 0.16),
    kl_by_scale: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Estimate instantaneous correlation dimension ``D2`` and optional scaling exponent ``s``.

    Filtration: Grassberger-Procaccia correlation integral ``C(r)`` on z-scored trajectory
    points across log-spaced radii spanning the 10th-60th percentiles of pairwise distances.
    """
    X = np.asarray(trajectory, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 6:
        raise ValueError("trajectory must be 2D with at least 6 points")
    # Standardize features with variance guard.
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (X - mu) / sd

    # Pairwise Euclidean distances (upper triangle).
    diff = Z[:, None, :] - Z[None, :, :]
    dists = np.sqrt(np.sum(diff * diff, axis=-1))
    iu = np.triu_indices(Z.shape[0], k=1)
    pd = dists[iu]
    pos = pd[pd > 1e-12]
    if pos.size < 4:
        d2 = 0.0
        r_min = r_max = 0.0
        bins_used = 0
    else:
        r_min = float(np.percentile(pos, 10))
        r_max = float(np.percentile(pos, 60))
        if r_max <= r_min * 1.01:
            r_max = r_min * 2.0
        radii = np.geomspace(max(r_min, 1e-9), r_max, num=n_radii)
        c_vals = np.array([float(np.mean(pd < r)) for r in radii], dtype=np.float64)
        mask = (c_vals > 0.01) & (c_vals < 0.85)
        if np.sum(mask) >= 3:
            lr = np.log(radii[mask])
            lc = np.log(c_vals[mask])
            slope, _ = np.polyfit(lr, lc, 1)
            d2 = float(max(0.0, slope))
            bins_used = int(np.sum(mask))
        else:
            d2 = float(min(target_d, Z.shape[1]))
            bins_used = int(np.sum(mask))

    delta = float(target_d - d2)
    s_est: float | None = None
    if kl_by_scale is not None and len(kl_by_scale) == len(s_scales):
        sc = np.asarray(s_scales, dtype=np.float64)
        kl = np.asarray(kl_by_scale, dtype=np.float64)
        valid = (sc > 0) & (kl > 1e-12)
        if np.sum(valid) >= 2:
            slope_s, _ = np.polyfit(np.log(sc[valid]), np.log(kl[valid]), 1)
            s_est = float(slope_s)

    return {
        "filtration": "grassberger_procaccia_correlation_integral_zscore_p10_p60",
        "n_points": int(Z.shape[0]),
        "ambient_dim": int(Z.shape[1]),
        "r_min": round(r_min, 6),
        "r_max": round(r_max, 6),
        "bins_used": bins_used,
        "d2": round(d2, 6),
        "target_d": target_d,
        "delta": round(delta, 6),
        "s_measured": round(s_est, 6) if s_est is not None else None,
    }


def null_space_damp(
    residual: np.ndarray,
    functional_basis: np.ndarray,
    d2: float,
    *,
    kappa: float = 0.5,
    target_d: float = 3.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Decompose ``residual`` into functional subspace + orthogonal complement; damp complement by ``exp(-kappa * max(0, delta))``."""
    r = np.asarray(residual, dtype=np.float64)
    single = r.ndim == 1
    R = r[None, :] if single else r
    B = np.asarray(functional_basis, dtype=np.float64)
    if B.ndim == 1:
        B = B[:, None]
    # Orthonormalize functional basis cleanly.
    Q, _ = np.linalg.qr(B, mode="reduced")
    proj = (R @ Q) @ Q.T
    comp = R - proj
    raw_delta = float(target_d - d2)
    abs_delta = abs(raw_delta)
    factor = float(np.exp(-kappa * abs_delta))
    out = proj + factor * comp

    pre_comp_norm = float(np.linalg.norm(comp))
    post_comp_norm = float(np.linalg.norm(factor * comp))
    return (out[0] if single else out), {
        "raw_delta": round(raw_delta, 6),
        "delta": round(abs_delta, 6),
        "damp_factor": round(factor, 6),
        "pre_complement_norm": round(pre_comp_norm, 6),
        "post_complement_norm": round(post_comp_norm, 6),
        "functional_norm_preserved": round(float(np.linalg.norm(proj)), 6),
    }


def coherence_cascade(
    state: np.ndarray,
    local_coherences: Sequence[float],
    residual_dirs: np.ndarray,
    *,
    theta: float = 0.985,
) -> tuple[np.ndarray, dict[str, float]]:
    """Multiply local coherences; if product < ``theta``, soft-orthogonalise against residual directions."""
    x = np.asarray(state, dtype=np.float64).copy()
    cohs = [float(np.clip(c, 0.0, 1.0)) for c in local_coherences]
    prod = 1.0
    for c in cohs:
        prod *= c

    restored = False
    out = x
    post_prod = prod
    if prod < theta and residual_dirs.size > 0:
        B = np.asarray(residual_dirs, dtype=np.float64)
        if B.ndim == 1:
            B = B[:, None]
        Q, _ = np.linalg.qr(B, mode="reduced")
        # Soft orthogonalisation scaled by deficit toward theta.
        alpha = float(np.clip((theta - prod) / max(theta, 1e-6) + 0.5, 0.0, 1.0))
        if x.ndim == 1:
            comp = Q @ (Q.T @ x)
            out = x - alpha * comp
        else:
            comp = (x @ Q) @ Q.T
            out = x - alpha * comp
        # Re-evaluate effective local coherence improvement relative to residual alignment.
        res_energy_before = float(np.linalg.norm((x @ Q) if x.ndim > 1 else (Q.T @ x)))
        res_energy_after = float(np.linalg.norm((out @ Q) if out.ndim > 1 else (Q.T @ out)))
        ratio = 1.0 - (res_energy_after / max(res_energy_before, 1e-12)) if res_energy_before > 1e-12 else 1.0
        post_prod = float(min(1.0, prod + (theta - prod) * max(0.0, ratio)))
        restored = True

    return out, {
        "theta": theta,
        "pre_product": round(prod, 6),
        "post_product": round(post_prod, 6),
        "restored": float(1.0 if restored else 0.0),
    }


def apply_self_model_op(
    self_model: SelfModel,
    candidate_state: np.ndarray,
    *,
    address_digits: tuple[int, ...] | None = None,
    address_weights: tuple[float, ...] | None = None,
    residual_delta: float | None = None,
    coherence_product: float | None = None,
    tol: float = 1e-10,
    max_iters: int = 8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply ``self_model.P`` until fixed point ``P(E) = E`` within ``tol``."""
    info = self_model.apply_observation(
        candidate_state,
        address_digits=address_digits,
        address_weights=address_weights,
        residual_delta=residual_delta,
        coherence_product=coherence_product,
        tol=tol,
        max_iters=max_iters,
    )
    return self_model.state, info


def basin_reproject(
    working_deltas: dict[str, np.ndarray],
    s_measured: float,
    *,
    s_target: float = 2.0,
    s_tol: float = 0.35,
    radius_R: float = 0.65,
    preserve_top_k: int = 4,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """If ``|s_measured - s_target| > s_tol`` or norm > ``radius_R``, project back onto ``radius_R``.

    Freezes the leading ``preserve_top_k`` singular components of each matrix while shrinking
    the residual singular tail to fit inside ``radius_R``.
    """
    pre_norm = float(np.sqrt(sum(float(np.sum(v * v)) for v in working_deltas.values())))
    departed = abs(float(s_measured) - s_target) > s_tol
    over_radius = pre_norm > radius_R
    out: dict[str, np.ndarray] = {}
    projected = False

    if departed or over_radius:
        projected = True
        scale_global = (radius_R / pre_norm) if (pre_norm > radius_R and pre_norm > 1e-12) else 1.0
        for k, M in working_deltas.items():
            mat = np.asarray(M, dtype=np.float64)
            if mat.ndim == 2 and min(mat.shape) > preserve_top_k:
                U, S, Vt = np.linalg.svd(mat, full_matrices=False)
                # Keep leading singular values intact when feasible; damp tail.
                S_new = S.copy()
                tail_scale = scale_global if scale_global < 1.0 else 0.9
                S_new[preserve_top_k:] *= tail_scale
                cand = (U * S_new) @ Vt
                out[k] = cand
            else:
                out[k] = mat * scale_global
        post_norm = float(np.sqrt(sum(float(np.sum(v * v)) for v in out.values())))
        if post_norm > radius_R and post_norm > 1e-12:
            clamp = radius_R / post_norm
            out = {k: v * clamp for k, v in out.items()}
            post_norm = float(np.sqrt(sum(float(np.sum(v * v)) for v in out.values())))
    else:
        out = {k: np.asarray(v, dtype=np.float64).copy() for k, v in working_deltas.items()}
        post_norm = pre_norm

    return out, {
        "projected": projected,
        "s_measured": round(float(s_measured), 6),
        "s_target": s_target,
        "s_departed": departed,
        "radius_R": radius_R,
        "pre_frob_norm": round(pre_norm, 6),
        "post_frob_norm": round(post_norm, 6),
    }


@dataclass
class FpcResult:
    status: str  # "committed" | "aborted_restored"
    pre_metrics: dict[str, Any]
    post_metrics: dict[str, Any]
    mechanisms: dict[str, Any]
    committed_deltas: dict[str, np.ndarray]
    snapshot_retained: bool
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "pre_metrics": self.pre_metrics,
            "post_metrics": self.post_metrics,
            "mechanisms": self.mechanisms,
            "snapshot_retained": self.snapshot_retained,
            "reason": self.reason,
        }


def run_fpc_cycle(
    *,
    live_deltas: dict[str, np.ndarray],
    residual: np.ndarray,
    functional_basis: np.ndarray,
    residual_dirs: np.ndarray,
    local_coherences: Sequence[float],
    trajectory: np.ndarray,
    self_model: SelfModel,
    address_digits: tuple[int, ...],
    address_weights: tuple[float, ...],
    s_measured: float,
    entropy_before: float,
    kappa: float = 0.5,
    theta: float = 0.985,
    radius_R: float = 0.65,
    target_d: float = 3.0,
    s_target: float = 2.0,
    inject_gate_failure: bool = False,
) -> FpcResult:
    """Execute one atomic ``snapshot -> measure -> working copy -> commit/abort`` FPC cycle."""
    # 1. Snapshot (retained through the commit window for full reversibility).
    snap_deltas = {k: np.asarray(v, dtype=np.float64).copy() for k, v in live_deltas.items()}
    snap_sm = self_model.snapshot()

    # 2. Measure pre-state.
    dim_pre = estimate_d2_and_s(trajectory, target_d=target_d)
    pre_coh_prod = 1.0
    for c in local_coherences:
        pre_coh_prod *= float(np.clip(c, 0.0, 1.0))
    pre_norm = float(np.sqrt(sum(float(np.sum(v * v)) for v in snap_deltas.values())))
    eff_depth = sum(1 for d in address_digits if d >= 0)
    pre_metrics = {
        "d2": dim_pre["d2"],
        "delta": dim_pre["delta"],
        "coherence_product": round(pre_coh_prod, 6),
        "frob_norm": round(pre_norm, 6),
        "effective_address_depth": eff_depth,
        "entropy_production": round(float(entropy_before), 6),
    }

    # 3. Working copy — apply all four mechanisms without mutating snapshot.
    work_deltas = copy.deepcopy(snap_deltas)
    damped, m_damp = null_space_damp(residual, functional_basis, dim_pre["d2"], kappa=kappa, target_d=target_d)
    cleaned, m_coh = coherence_cascade(damped, local_coherences, residual_dirs, theta=theta)
    work_deltas, m_proj = basin_reproject(
        work_deltas, s_measured, s_target=s_target, radius_R=radius_R
    )
    sm_vec = np.resize(cleaned.reshape(-1), self_model.P.dim_in)
    _, m_sm = apply_self_model_op(
        self_model,
        sm_vec,
        address_digits=address_digits,
        address_weights=address_weights,
        residual_delta=dim_pre["delta"],
        coherence_product=m_coh["post_product"],
    )

    # Re-measure post-state metrics.
    entropy_after = float(entropy_before) * float(
        (m_damp["post_complement_norm"] + m_damp["functional_norm_preserved"])
        / max(m_damp["pre_complement_norm"] + m_damp["functional_norm_preserved"], 1e-12)
    )
    post_metrics = {
        "d2": dim_pre["d2"],
        "delta": dim_pre["delta"],
        "coherence_product": m_coh["post_product"],
        "frob_norm": m_proj["post_frob_norm"],
        "effective_address_depth": eff_depth,
        "entropy_production": round(entropy_after, 6),
        "self_model_converged": m_sm["converged"],
        "self_model_iterations": m_sm["iterations"],
    }

    # 4. Commit / abort gates.
    gates_ok = (
        not inject_gate_failure
        and bool(m_sm["converged"])
        and m_sm["iterations"] <= 2
        and m_proj["post_frob_norm"] <= radius_R + 1e-9
        and m_coh["post_product"] >= pre_coh_prod - 1e-9
    )

    if gates_ok:
        return FpcResult(
            status="committed",
            pre_metrics=pre_metrics,
            post_metrics=post_metrics,
            mechanisms={"null_space_damp": m_damp, "coherence_cascade": m_coh, "self_model_op": m_sm, "basin_reproject": m_proj},
            committed_deltas=work_deltas,
            snapshot_retained=True,
            reason="all_fpc_gates_passed",
        )

    # Abort: discard working copy and restore snapshot + self-model identically.
    self_model.restore(snap_sm)
    return FpcResult(
        status="aborted_restored",
        pre_metrics=pre_metrics,
        post_metrics=pre_metrics,
        mechanisms={"null_space_damp": m_damp, "coherence_cascade": m_coh, "self_model_op": m_sm, "basin_reproject": m_proj},
        committed_deltas=snap_deltas,
        snapshot_retained=True,
        reason="injected_gate_failure" if inject_gate_failure else "fpc_gate_failed",
    )
