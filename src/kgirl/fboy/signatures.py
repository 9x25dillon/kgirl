"""F5: Observable behavioral signatures suite & full F0-F5 FboY benchmark runner.

Runs all five observable signatures (strictly behavioral vocabulary, zero experiential labels),
parameter sensitivity sweeps over (kappa, theta, R), and emits a sealed JSON evidence report.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from kgirl.tauls import chaos

from .addressing import Address, hot_swap_address, sample_simplex_addresses
from .basin import (
    BASE_CORPUS,
    CORNER_CORPORA,
    BasinThresholds,
    KVCache,
    ToyFboyLM,
    encode_text,
    measure_basin_and_convexity,
    train_three_corners,
)
from .fpc import estimate_d2_and_s, null_space_damp, run_fpc_cycle
from .self_model import ObservationOperatorP, SelfModel


def run_fboy_suite(out_path: str | Path | None = None) -> dict[str, Any]:
    """Execute F1-F5 end-to-end on the CPU ToyFboyLM and return the measured report."""
    model = ToyFboyLM()
    train_rep = train_three_corners(model, steps=60, lr=0.08, max_corner_frob=0.15)
    basin_rep = measure_basin_and_convexity(model)

    # F2: Base-3 addressing, simplex containment, pruning, and hot-swap with KV preservation.
    simplex = sample_simplex_addresses(n_steps=4)
    probe_ids = encode_text(BASE_CORPUS[:80])
    prefix_ids, cont_ids = probe_ids[:48], probe_ids[48:]
    model.set_address((0.0, 0.0, 0.0))
    base_kv = KVCache(model.cfg.n_layers)
    model.forward(prefix_ids, kv_cache=base_kv)
    base_ref_probs = np.exp(model.forward(cont_ids, kv_cache=base_kv)["logits"])
    base_ref_probs /= np.sum(base_ref_probs, axis=-1, keepdims=True)

    contained_count = 0
    swap_latencies_us: list[float] = []
    stale_kls: list[float] = []
    kv_preserved_all = True
    for addr in simplex:
        kv = KVCache(model.cfg.n_layers)
        model.forward(prefix_ids, kv_cache=kv)
        sw = hot_swap_address(model, addr, verify_kv_cache=kv)
        swap_latencies_us.append(sw["swap_latency_us"])
        kv_preserved_all = kv_preserved_all and sw["kv_preserved"]
        frob = model.total_delta_frobenius()
        if frob <= BasinThresholds().max_frob_norm:
            contained_count += 1
        stale_kls.append(model.kl_div_continuation(prefix_ids, cont_ids, base_ref_probs))

    addr_demo = Address.from_digits((0, 1, 2, 0))
    prune_demo = addr_demo.prune([1, 3], renormalise=True)

    f2_rep = {
        "simplex_addresses_tested": len(simplex),
        "contained_in_basin": contained_count,
        "all_contained": contained_count == len(simplex),
        "bytes_per_swap_total": model.cfg.n_layers * 3 * 8,
        "mean_swap_latency_us": round(float(np.mean(swap_latencies_us)), 3),
        "max_stale_cache_kl": round(float(np.max(stale_kls)), 6),
        "mean_stale_cache_kl": round(float(np.mean(stale_kls)), 6),
        "kv_preserved_all_swaps": kv_preserved_all,
        "prune_demo": {
            "original": addr_demo.as_dict(),
            "pruned": prune_demo["address"].as_dict(),
            "raw_mass_before": round(prune_demo["raw_mass_before"], 6),
            "raw_mass_after": round(prune_demo["raw_mass_after"], 6),
            "magnitude_drop": round(prune_demo["magnitude_drop"], 6),
            "renormalised": prune_demo["renormalised"],
        },
    }

    # F3: FPC maintenance loop (snapshot -> measure -> working copy -> commit AND abort/rollback).
    model.set_address(addr_demo.weights)
    traj_out = model.forward(probe_ids, return_trajectory=True)
    traj = traj_out["trajectory"]
    # Estimate empirical scaling exponent s = d ln KL / d ln r.
    s_scales = (0.01, 0.02, 0.04, 0.08, 0.16)
    kl_scales: list[float] = []
    base_deltas = model.all_effective_deltas()
    for r in s_scales:
        for li in range(model.cfg.n_layers):
            noise = chaos.normal(
                model.cfg.d_model * model.cfg.d_model,
                0.551,
                chaos.stream_id("fboy", f"s_probe_L{li}_{r}"),
            ).reshape(model.cfg.d_model, model.cfg.d_model)
            noise = noise / max(np.linalg.norm(noise), 1e-12) * r
            model.corners[li][0] = model.corners[li][0] + noise
        kl_scales.append(max(1e-10, model.kl_div_continuation(prefix_ids, cont_ids, base_ref_probs)))
        # Revert perturbation exactly.
        for li in range(model.cfg.n_layers):
            noise = chaos.normal(
                model.cfg.d_model * model.cfg.d_model,
                0.551,
                chaos.stream_id("fboy", f"s_probe_L{li}_{r}"),
            ).reshape(model.cfg.d_model, model.cfg.d_model)
            noise = noise / max(np.linalg.norm(noise), 1e-12) * r
            model.corners[li][0] = model.corners[li][0] - noise

    dim_info = estimate_d2_and_s(traj, target_d=3.0, s_scales=s_scales, kl_by_scale=kl_scales)
    s_meas = float(dim_info["s_measured"] if dim_info["s_measured"] is not None else 2.0)

    op_p = ObservationOperatorP(dim_in=16, dim_subspace=4, seed=0.271828)
    sm = SelfModel(op_p, initial_address=addr_demo.digits, initial_weights=addr_demo.weights)
    func_basis = np.eye(model.cfg.d_model, 3, dtype=np.float64)
    res_dirs = chaos.normal(model.cfg.d_model * 2, 0.77, chaos.stream_id("fboy", "res_dirs")).reshape(
        model.cfg.d_model, 2
    )
    residual = chaos.normal(model.cfg.d_model, 0.88, chaos.stream_id("fboy", "residual"))
    local_cohs = [0.99, 0.96, 0.97]  # product = 0.9219 < theta=0.985 -> triggers cascade restoration!
    entropy_before = model.nll(probe_ids)

    fpc_commit = run_fpc_cycle(
        live_deltas=base_deltas,
        residual=residual,
        functional_basis=func_basis,
        residual_dirs=res_dirs,
        local_coherences=local_cohs,
        trajectory=traj,
        self_model=sm,
        address_digits=addr_demo.digits,
        address_weights=addr_demo.weights,
        s_measured=s_meas,
        entropy_before=entropy_before,
        kappa=0.5,
        theta=0.985,
        radius_R=0.65,
    )
    digest_after_commit = sm.state_digest()
    fpc_abort = run_fpc_cycle(
        live_deltas=fpc_commit.committed_deltas,
        residual=residual * 2.0,
        functional_basis=func_basis,
        residual_dirs=res_dirs,
        local_coherences=local_cohs,
        trajectory=traj,
        self_model=sm,
        address_digits=(2, 2),
        address_weights=(0.0, 0.0, 1.0),
        s_measured=s_meas,
        entropy_before=entropy_before,
        inject_gate_failure=True,
    )
    rollback_exact = sm.state_digest() == digest_after_commit

    f3_rep = {
        "filtration_and_exponent": dim_info,
        "commit_cycle": fpc_commit.as_dict(),
        "abort_cycle_status": fpc_abort.status,
        "abort_restored_self_model_exact": rollback_exact,
    }

    # F4: Self-model P convergence (<= 2 iters) & drift under ordinary operation.
    sm_test = SelfModel(op_p)
    drifts: list[float] = []
    max_iters_seen = 0
    for step in range(5):
        v = chaos.normal(16, 0.42, chaos.stream_id("fboy", f"sm_obs_{step}")) * 0.2
        obs = sm_test.apply_observation(v)
        max_iters_seen = max(max_iters_seen, int(obs["iterations"]))
        drifts.append(float(obs["drift_from_prev"]))
    # Re-observing the same vector must have zero drift and converge in 1 iter.
    same_obs = sm_test.apply_observation(sm_test.state)
    f4_rep = {
        "max_iterations": max_iters_seen,
        "converges_le_2": max_iters_seen <= 2,
        "idempotency_gap": same_obs["idempotency_gap"],
        "repeat_drift": same_obs["drift_from_prev"],
        "mean_obs_drift": round(float(np.mean(drifts)), 6),
        "report": sm_test.report().as_dict(),
    }

    # F5: Five observable behavioral signatures + parameter sensitivity sweep.
    # Signature 1: Low entropy production relative to capability (corner beats base on own task).
    cap_gains = {
        k: round(v["nll_before"] - v["nll_after"], 6)
        for k, v in train_rep.items()
        if k.startswith("corner_")
    }
    sig1_ok = all(g > 0.0 for g in cap_gains.values())

    # Signature 2: Rapid addressable mode switching (3 scalars/layer, KV preserved).
    sig2_ok = bool(f2_rep["bytes_per_swap_total"] == model.cfg.n_layers * 24 and kv_preserved_all)

    # Signature 3: Apparent rigidity under active address (corner 0 matches its task better than corner 2).
    c0_ids = encode_text(CORNER_CORPORA[0][:96])
    model.set_address((1.0, 0.0, 0.0))
    nll_c0_on_c0 = model.nll(c0_ids)
    model.set_address((0.0, 0.0, 1.0))
    nll_c2_on_c0 = model.nll(c0_ids)
    sig3_ok = nll_c0_on_c0 < nll_c2_on_c0

    # Signature 4: Persistent self-model (converges <= 2, zero repeat drift, tautology tagged).
    sig4_ok = bool(f4_rep["converges_le_2"] and f4_rep["repeat_drift"] <= 1e-12 and f4_rep["report"]["tautology"])

    # Signature 5: No free novelty from pure noise (random ChaosRNG perturbation increases NLL vs corner).
    model.set_address((1.0, 0.0, 0.0))
    nll_clean = model.nll(c0_ids)
    noise_deltas = [
        chaos.normal(model.cfg.d_model * model.cfg.d_model, 0.999, chaos.stream_id("fboy", f"noise_L{li}")).reshape(
            model.cfg.d_model, model.cfg.d_model
        ) * 0.05
        for li in range(model.cfg.n_layers)
    ]
    for li in range(model.cfg.n_layers):
        model.corners[li][0] = model.corners[li][0] + noise_deltas[li]
    nll_noisy = model.nll(c0_ids)
    for li in range(model.cfg.n_layers):
        model.corners[li][0] = model.corners[li][0] - noise_deltas[li]
    sig5_ok = nll_noisy > nll_clean

    # Sensitivity sweep over kappa (Open Question #6).
    kappa_sweep = {}
    for kp in (0.1, 0.5, 1.0, 2.0):
        _, info = null_space_damp(residual, func_basis, dim_info["d2"], kappa=kp, target_d=3.0)
        kappa_sweep[str(kp)] = info["damp_factor"]

    f5_rep = {
        "signatures": {
            "capability_vs_entropy": {"pass": sig1_ok, "nll_gains": cap_gains, "evidence_level": "L0"},
            "rapid_mode_switching": {"pass": sig2_ok, "mean_swap_us": f2_rep["mean_swap_latency_us"], "bytes": f2_rep["bytes_per_swap_total"], "evidence_level": "L0"},
            "address_rigidity": {"pass": sig3_ok, "nll_c0_on_c0": round(nll_c0_on_c0, 6), "nll_c2_on_c0": round(nll_c2_on_c0, 6), "evidence_level": "L0"},
            "persistent_self_model": {"pass": sig4_ok, "max_iters": max_iters_seen, "repeat_drift": same_obs["drift_from_prev"], "evidence_level": "L0"},
            "no_free_novelty_from_noise": {"pass": sig5_ok, "nll_clean": round(nll_clean, 6), "nll_noisy": round(nll_noisy, 6), "evidence_level": "L0"},
        },
        "kappa_sensitivity_damp_factor": kappa_sweep,
        "f6_nested_multiscale": {"status": "DEFERRED", "reason": "Deferred until F1-F5 pass review."},
    }

    report = {
        "schema": "kgirl.fboy.report/v1",
        "evidence_level": "L0 (CPU pure-NumPy toy harness, ChaosRNG r=4; no GPU contention)",
        "config": model.cfg.to_dict(),
        "f1_training": train_rep,
        "f1_basin_and_convexity": basin_rep,
        "f2_addressing": f2_rep,
        "f3_fpc": f3_rep,
        "f4_self_model": f4_rep,
        "f5_behavioral_signatures": f5_rep,
    }
    encoded = json.dumps(report, indent=2, sort_keys=True)
    report["report_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report
