"""EFL v2.0 Cross-Scale Coherence Closure and 4-Cell Diagnostic Protocol (Level 0 instrument).

Implements all five methodological upgrades derived from §10 of the pre-registered EFL-IWME cascade study's results:
  1. Local 3-scale closure D_loc = max_k D(k-1, k+1) alongside global D(1, n) — retains full power
     when weak or opposite-sign links cancel end-to-end coherence (fixes NEGSKIP).
  2. Self-calibrated surrogate bands: raw defects calibrated from surrogates of a chain fitted to
     raw signals; normal-score defects calibrated from surrogates of a chain fitted to the
     normal-scored signals (fixes NLSKIP and B3 attribution).
  3. 4-cell classification (neither / raw-only / score-only / both) recognizing the Gaussian-copula
     boundary (fixes QUAD and CUBE mislabeling).
  4. Residual-walk sufficiency tested against each model's own surrogate band (no noise-ratio
     division, fixing A5(iii)).
  5. Paired with exact Gaussian KL / MDL model comparison (chain vs full vs diagonal).

All surrogate randomness comes strictly from fractional-seed `kgirl.tauls.chaos`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..tauls import chaos

Array = np.ndarray

ADJACENT_LINEAR = "adjacent_linear"
MONOTONE_DISTORTION = "monotone_layer_distortion"
NONLINEAR_COPULA = "nonlinear_adjacent_copula"
NON_ADJACENT_STRUCTURAL = "non_adjacent_or_structural"


def _inv_norm_cdf(p: Array) -> Array:
    """Acklam's rational approximation to the standard normal quantile function (max error < 1.15e-9).
    Pure numpy — zero scipy dependency."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)

    plow = 0.02425
    phigh = 1.0 - plow
    out = np.empty_like(p)

    lo = p < plow
    hi = p > phigh
    mid = ~(lo | hi)

    if np.any(lo):
        q = np.sqrt(-2.0 * np.log(p[lo]))
        out[lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        out[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    if np.any(hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p[hi]))
        out[hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    return out


def normal_scores(signals: Array) -> Array:
    """Replace each column (scale) with the van der Waerden normal scores of its ranks.
    Undoes any strictly monotone layer distortion."""
    x = np.asarray(signals, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("signals must be 2D (samples x scales)")
    n, d = x.shape
    out = np.empty((n, d), dtype=np.float64)
    for col in range(d):
        order = np.argsort(x[:, col], kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        # Average tied ranks
        sorted_vals = x[order, col]
        if n > 1 and np.any(sorted_vals[1:] == sorted_vals[:-1]):
            i = 0
            while i < n:
                j = i + 1
                while j < n and sorted_vals[j] == sorted_vals[i]:
                    j += 1
                if j - i > 1:
                    ranks[order[i:j]] = 0.5 * (i + 1 + j)
                i = j
        out[:, col] = _inv_norm_cdf(ranks / (n + 1.0))
    return out


def second_moments(signals: Array, center: bool = True) -> Array:
    """Sample covariance (when center=True) or uncentered second-moment matrix (scales x scales)."""
    x = np.asarray(signals, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 3:
        raise ValueError("need at least 2 samples and 3 scales")
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    return (x.T @ x) / float(x.shape[0])


def coherence(cov: Array, a: int, b: int) -> float:
    """Squared correlation Corr^2(Y_a, Y_b) from covariance matrix; scales are 1-indexed."""
    denom = float(cov[a - 1, a - 1] * cov[b - 1, b - 1])
    if denom <= 0.0:
        return 0.0
    return float(np.clip((cov[a - 1, b - 1] ** 2) / denom, 0.0, 1.0))


def adjacent_coherences(cov: Array) -> List[float]:
    return [coherence(cov, k - 1, k) for k in range(2, cov.shape[0] + 1)]


def closure_ratio(cov: Array, a: int = 1, b: Optional[int] = None, eps: float = 1e-300) -> float:
    """R(a, b) = Corr^2(Y_a, Y_b) / prod_{k=a+1..b} psi_k."""
    b = cov.shape[0] if b is None else b
    if not (1 <= a < b <= cov.shape[0]):
        raise ValueError("need 1 <= a < b <= number of scales")
    adj = math.prod(max(coherence(cov, k - 1, k), eps) for k in range(a + 1, b + 1))
    return max(coherence(cov, a, b), eps) / adj


def closure_defect(cov: Array, a: int = 1, b: Optional[int] = None) -> float:
    """D(a, b) = |log2 R(a, b)|; 0 means exact multiplicative EFL closure."""
    return abs(math.log2(closure_ratio(cov, a, b)))


def local_profile(cov: Array) -> Array:
    """Local 3-scale defects D(k-1, k+1) for k = 2 .. n-1."""
    return np.array([closure_defect(cov, k - 1, k + 1) for k in range(2, cov.shape[0])], dtype=np.float64)


def local_closure_defect(cov: Array) -> float:
    """EFL v2.0 primary local statistic: D_loc = max_k D(k-1, k+1)."""
    prof = local_profile(cov)
    return float(prof.max()) if prof.size else 0.0


def chain_covariance(variances: Array, adjacent_corr: Array) -> Array:
    """Exact covariance of the scale-Markov Gaussian with given variances and adjacent correlations."""
    n = len(variances)
    adj = np.clip(np.asarray(adjacent_corr, dtype=np.float64), -0.999999, 0.999999)
    log_abs = np.concatenate([[0.0], np.cumsum(np.log(np.maximum(np.abs(adj), 1e-300)))])
    signs = np.concatenate([[1.0], np.cumprod(np.where(adj >= 0.0, 1.0, -1.0))])
    corr = np.exp(-np.abs(np.subtract.outer(log_abs, log_abs))) * np.outer(signs, signs)
    sd = np.sqrt(np.maximum(np.asarray(variances, dtype=np.float64), 1e-30))
    return corr[:n, :n] * np.outer(sd, sd)


def fit_scale_chain(signals: Array, center: bool = True) -> Array:
    """Maximum-likelihood Gaussian scale-Markov covariance (k = 2d - 1 parameters)."""
    s = second_moments(signals, center=center)
    var = np.maximum(np.diag(s), 1e-30)
    adj = np.array(
        [s[k - 1, k] / math.sqrt(float(var[k - 1] * var[k])) for k in range(1, s.shape[0])],
        dtype=np.float64,
    )
    return chain_covariance(var, adj)


def gaussian_kl_bits(true_cov: Array, model_cov: Array) -> float:
    """KL(N(0, true_cov) || N(0, model_cov)) in bits per sample."""
    d = true_cov.shape[0]
    reg = 1e-12 * np.eye(d)
    sig_t = np.asarray(true_cov, dtype=np.float64) + reg
    sig_m = np.asarray(model_cov, dtype=np.float64) + reg
    inv_m_t = np.linalg.solve(sig_m, sig_t)
    _, logdet_t = np.linalg.slogdet(sig_t)
    _, logdet_m = np.linalg.slogdet(sig_m)
    val = 0.5 * (float(np.trace(inv_m_t)) - d + float(logdet_m - logdet_t)) / math.log(2.0)
    return max(0.0, val)


def _draw_gaussian(cov: Array, n_samples: int, seed: float, stream: int) -> Array:
    d = cov.shape[0]
    z = chaos.normal(n_samples * d, seed=seed, stream=stream).reshape(n_samples, d)
    # Regularize slightly for numerical safety on near-singular chains
    jitter = 1e-12 * float(np.trace(cov) / max(d, 1))
    chol = np.linalg.cholesky(cov + jitter * np.eye(d))
    return z @ chol.T


def self_calibrated_bands(
    signals: Array,
    *,
    surrogates: int = 120,
    level: float = 0.95,
    seed: float = 0.4123,
    center: bool = True,
) -> Dict[str, float]:
    """EFL v2.0 self-calibrated surrogate bands (fixes NLSKIP & B3):
      - Raw global/local bands drawn from a scale-Markov chain fitted to the raw signals.
      - Normal-score global/local bands drawn from a scale-Markov chain fitted to the
        normal-scored signals themselves.
    """
    x = np.asarray(signals, dtype=np.float64)
    n, _ = x.shape
    cov_raw_chain = fit_scale_chain(x, center=center)
    scored = normal_scores(x)
    cov_ns_chain = fit_scale_chain(scored, center=center)

    raw_g, raw_l, ns_g, ns_l = [], [], [], []
    base_raw = chaos.stream_id("efl_v2", "raw_surrogate", n, x.shape[1])
    base_ns = chaos.stream_id("efl_v2", "ns_surrogate", n, x.shape[1])
    for r in range(surrogates):
        sr = _draw_gaussian(cov_raw_chain, n, seed=seed, stream=base_raw + r)
        cr = second_moments(sr, center=center)
        raw_g.append(closure_defect(cr))
        raw_l.append(local_closure_defect(cr))

        sn = _draw_gaussian(cov_ns_chain, n, seed=seed, stream=base_ns + r)
        cn = second_moments(normal_scores(sn), center=center)
        ns_g.append(closure_defect(cn))
        ns_l.append(local_closure_defect(cn))

    return {
        "raw_global": float(np.quantile(raw_g, level)),
        "raw_local": float(np.quantile(raw_l, level)),
        "ns_global": float(np.quantile(ns_g, level)),
        "ns_local": float(np.quantile(ns_l, level)),
    }


def classify_4cell(raw_violates: bool, ns_violates: bool) -> str:
    """EFL v2.0 4-cell classification rule (fixes QUAD/CUBE copula misattribution)."""
    if not raw_violates and not ns_violates:
        return ADJACENT_LINEAR
    if raw_violates and not ns_violates:
        return MONOTONE_DISTORTION
    if not raw_violates and ns_violates:
        return NONLINEAR_COPULA
    return NON_ADJACENT_STRUCTURAL


@dataclass
class ClosureReport:
    n_samples: int
    n_scales: int
    adjacent_coherences: List[float]
    raw_global: float
    raw_local: float
    ns_global: float
    ns_local: float
    bands: Dict[str, float]
    raw_violates: bool
    ns_violates: bool
    classification: str
    chain_vs_full_kl_bits: float
    mdl_chain_bits: float
    mdl_full_bits: float
    mdl_diagonal_bits: float
    local_profile_raw: List[float]
    local_profile_ns: List[float]
    evidence_level: str = "L0 (instrument diagnostic)"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _gaussian_mdl_bits(emp_cov: Array, model_cov: Array, n_samples: int, k_params: int) -> float:
    """Two-part Gaussian description length (NLL + (k/2) log2 N) in total bits."""
    d = emp_cov.shape[0]
    reg = 1e-12 * np.eye(d)
    sig_m = model_cov + reg
    _, logdet_m = np.linalg.slogdet(sig_m)
    inv_m_s = np.linalg.solve(sig_m, emp_cov + reg)
    nll_nats = 0.5 * n_samples * (d * math.log(2.0 * math.pi) + float(logdet_m) + float(np.trace(inv_m_s)))
    return nll_nats / math.log(2.0) + 0.5 * k_params * math.log2(max(n_samples, 2))


def analyze_layers(
    signals: Array,
    *,
    surrogates: int = 120,
    level: float = 0.95,
    seed: float = 0.4123,
    center: bool = True,
) -> ClosureReport:
    """Run the full EFL v2.0 cross-scale closure & MDL analysis on (samples x scales) data."""
    x = np.asarray(signals, dtype=np.float64)
    n, d = x.shape
    cov_raw = second_moments(x, center=center)
    cov_ns = second_moments(normal_scores(x), center=center)
    cov_chain = fit_scale_chain(x, center=center)
    cov_diag = np.diag(np.diag(cov_raw))

    raw_g = closure_defect(cov_raw)
    raw_l = local_closure_defect(cov_raw)
    ns_g = closure_defect(cov_ns)
    ns_l = local_closure_defect(cov_ns)

    bands = self_calibrated_bands(x, surrogates=surrogates, level=level, seed=seed, center=center)
    raw_v = (raw_l > bands["raw_local"]) or (raw_g > bands["raw_global"])
    ns_v = (ns_l > bands["ns_local"]) or (ns_g > bands["ns_global"])
    label = classify_4cell(raw_v, ns_v)

    k_chain = 2 * d - 1
    k_full = d * (d + 1) // 2
    k_diag = d
    return ClosureReport(
        n_samples=n,
        n_scales=d,
        adjacent_coherences=adjacent_coherences(cov_raw),
        raw_global=raw_g,
        raw_local=raw_l,
        ns_global=ns_g,
        ns_local=ns_l,
        bands=bands,
        raw_violates=bool(raw_v),
        ns_violates=bool(ns_v),
        classification=label,
        chain_vs_full_kl_bits=gaussian_kl_bits(cov_raw, cov_chain),
        mdl_chain_bits=_gaussian_mdl_bits(cov_raw, cov_chain, n, k_chain),
        mdl_full_bits=_gaussian_mdl_bits(cov_raw, cov_raw, n, k_full),
        mdl_diagonal_bits=_gaussian_mdl_bits(cov_raw, cov_diag, n, k_diag),
        local_profile_raw=local_profile(cov_raw).tolist(),
        local_profile_ns=local_profile(cov_ns).tolist(),
    )


def analyze_residuals(
    increments: Array,
    *,
    surrogates: int = 120,
    level: float = 0.95,
    seed: float = 0.4123,
) -> ClosureReport:
    """Test whether a model's prediction residuals e_1 .. e_n form an uncorrelated-increment walk
    (EFL v2.0 repair of A5: self-calibrated band, no division by near-zero noise)."""
    walk = np.cumsum(np.asarray(increments, dtype=np.float64), axis=1)
    return analyze_layers(walk, surrogates=surrogates, level=level, seed=seed, center=True)
