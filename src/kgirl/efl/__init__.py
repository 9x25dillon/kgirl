"""Emergent Fractal Law (EFL v2.0) — verified mathematical core, closure diagnostics,
regularized wake-field PDE solver, operational AI coherence, and research trajectory registry.

Every module here is deterministic (fractional-seed `kgirl.tauls.chaos`, never `random` or
`np.random`), pure numpy + stdlib (no torch dependency), and follows the kgirl Evidence Level
standard (L0 established, L1 extrapolation, L2 open empirical hypothesis, L3 speculative).
"""

from .closure import (
    ADJACENT_LINEAR,
    MONOTONE_DISTORTION,
    NON_ADJACENT_STRUCTURAL,
    NONLINEAR_COPULA,
    ClosureReport,
    adjacent_coherences,
    analyze_layers,
    analyze_residuals,
    chain_covariance,
    classify_4cell,
    closure_defect,
    closure_ratio,
    fit_scale_chain,
    gaussian_kl_bits,
    local_closure_defect,
    local_profile,
    normal_scores,
    second_moments,
    self_calibrated_bands,
)
from .coherence import (
    coherence_gate,
    coherence_rerank,
    kuramoto_coherence,
    spectral_coherence,
)
from .law import (
    HutchinsonOperator,
    ReflectiveObservation,
    fractal_dimension,
    renyi_spectrum,
    wasserstein_1d,
)
from .trajectories import (
    DEAD_ENDS,
    INVARIANTS,
    TRAJECTORIES,
    TrajectoryRecord,
    format_registry,
    query_trajectories,
)
from .wake import (
    WakeResult,
    cfl_limit_massive,
    coherence_steady_state,
    decoherence_pulse_exact,
    mollified_vortex_source,
    run_efl_wake,
    steady_wake_1d,
    step_coherence,
    step_entropy,
    vorticity_curl_2d,
)

__all__ = [
    # Law
    "HutchinsonOperator",
    "ReflectiveObservation",
    "fractal_dimension",
    "renyi_spectrum",
    "wasserstein_1d",
    # Closure
    "ADJACENT_LINEAR",
    "MONOTONE_DISTORTION",
    "NONLINEAR_COPULA",
    "NON_ADJACENT_STRUCTURAL",
    "ClosureReport",
    "adjacent_coherences",
    "analyze_layers",
    "analyze_residuals",
    "chain_covariance",
    "classify_4cell",
    "closure_defect",
    "closure_ratio",
    "fit_scale_chain",
    "gaussian_kl_bits",
    "local_closure_defect",
    "local_profile",
    "normal_scores",
    "second_moments",
    "self_calibrated_bands",
    # Wake
    "WakeResult",
    "cfl_limit_massive",
    "coherence_steady_state",
    "decoherence_pulse_exact",
    "mollified_vortex_source",
    "run_efl_wake",
    "steady_wake_1d",
    "step_coherence",
    "step_entropy",
    "vorticity_curl_2d",
    # Coherence
    "coherence_gate",
    "coherence_rerank",
    "kuramoto_coherence",
    "spectral_coherence",
    # Trajectories
    "DEAD_ENDS",
    "INVARIANTS",
    "TRAJECTORIES",
    "TrajectoryRecord",
    "format_registry",
    "query_trajectories",
]
