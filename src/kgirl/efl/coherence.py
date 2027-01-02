"""EFL v2.0 Repaired Operational AI Phase Coherence (Fixes V46 / v1.0 eq. 4.10).

Retires v1.0's broken eigenvector-max formula (which scored M identical answers 0, mutually
orthogonal answers 1, and divided by zero on antipodal pairs) in favor of:
  - kuramoto_coherence(E): sign-aware rescaled squared mean resultant length (default).
    Identical -> 1.0, orthogonal -> 0.0, antipodal -> 0.0.
  - spectral_coherence(E): sign-blind axial alignment via principal Gram eigenvalue share.
    Identical -> 1.0, orthogonal -> 0.0, antipodal -> 1.0.
  - coherence_gate / coherence_rerank: operational consensus gating & RAG reranking (Level 2
    when applied to downstream language/coding tasks).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

Array = np.ndarray


def _unit_rows(embs: Array) -> Array:
    e = np.atleast_2d(np.asarray(embs, dtype=np.float64))
    if e.ndim != 2 or e.shape[1] == 0:
        raise ValueError("embeddings must be a non-empty 2D array (M x d)")
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    return e / np.maximum(norms, 1e-12)


def kuramoto_coherence(embs: Array) -> float:
    """Sign-aware Kuramoto order parameter on unit embeddings:
        PC_res(E) = clip((||mean(e_i)||^2 - 1/M) / (1 - 1/M), 0, 1).
    Returns 1.0 for identical vectors, 0.0 for mutually orthogonal or antipodal pairs.
    """
    e = _unit_rows(embs)
    m = e.shape[0]
    if m < 2:
        return 1.0
    r2 = float(np.linalg.norm(e.mean(axis=0)) ** 2)
    return float(np.clip((r2 - 1.0 / m) / (1.0 - 1.0 / m), 0.0, 1.0))


def spectral_coherence(embs: Array) -> float:
    """Sign-blind axial alignment from the principal eigenvalue of K = E E^T:
        PC_spec(E) = clip((lambda_max(K)/M - 1/M) / (1 - 1/M), 0, 1).
    Returns 1.0 for identical or antipodal vectors, 0.0 for mutually orthogonal vectors.
    """
    e = _unit_rows(embs)
    m = e.shape[0]
    if m < 2:
        return 1.0
    lam = float(np.linalg.eigvalsh(e @ e.T)[-1])
    return float(np.clip((lam / m - 1.0 / m) / (1.0 - 1.0 / m), 0.0, 1.0))


def coherence_gate(
    embs: Array,
    *,
    boundary_energy: float = 0.0,
    tau_hi: float = 0.65,
    e_safe: float = 0.30,
    sign_aware: bool = True,
) -> Dict[str, Any]:
    """Evaluate the repaired EFL v2.0 consensus gating rule."""
    pc_res = kuramoto_coherence(embs)
    pc_spec = spectral_coherence(embs)
    pc = pc_res if sign_aware else pc_spec
    accept = (pc >= tau_hi) and (float(boundary_energy) <= e_safe)
    return {
        "accept": bool(accept),
        "pc_kuramoto": pc_res,
        "pc_spectral": pc_spec,
        "pc_used": pc,
        "boundary_energy": float(boundary_energy),
        "tau_hi": float(tau_hi),
        "e_safe": float(e_safe),
        "sign_aware": bool(sign_aware),
        "evidence_level": "L0 (metric) / L2 (downstream task utility)",
    }


def coherence_rerank(
    query: Array,
    docs: Array,
    *,
    boundary_energies: Optional[Sequence[float]] = None,
    alpha: float = 1.0,
    beta: float = 0.25,
    lam_pen: float = 0.20,
) -> List[Dict[str, float]]:
    """Rank candidate document embeddings using query similarity, centroid coherence alignment,
    and optional boundary-energy penalty:
        s_i = alpha * <q, f_i> + beta * <mean(f), f_i> - lam_pen * E_b(i).
    """
    q = _unit_rows(np.atleast_2d(query))[0]
    f = _unit_rows(docs)
    n = f.shape[0]
    centroid = f.mean(axis=0)
    c_norm = float(np.linalg.norm(centroid))
    if c_norm > 1e-12:
        centroid = centroid / c_norm
    energies = np.zeros(n, dtype=np.float64) if boundary_energies is None else np.asarray(boundary_energies, dtype=np.float64)
    if energies.shape[0] != n:
        raise ValueError("boundary_energies length must match number of docs")

    sim_q = f @ q
    sim_c = f @ centroid
    scores = alpha * sim_q + beta * sim_c - lam_pen * energies
    order = np.argsort(-scores, kind="mergesort")
    return [
        {
            "index": int(idx),
            "score": float(scores[idx]),
            "query_sim": float(sim_q[idx]),
            "coherence_align": float(sim_c[idx]),
            "boundary_energy": float(energies[idx]),
        }
        for idx in order
    ]
