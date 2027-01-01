"""Follow-up CPU-only PyTorch ToyCouncilLM measurements (a)-(f) for FboY.

Strictly L0 measurements on a random-init toy model (no GPU usage, no changes to
``~/Qwen4``, ``ChaosRNG`` only, unchanged thresholds):
  (a) Refined F1 Frobenius cap sweep: 0.05..1.0 and quadratic fit of 1 - min_stat_cos.
  (b) Address rigidity diagonal vs best off-diagonal loss margins across 5 seeds.
  (c) F3 KL(r) scaling rerun in float64 (plus float32 comparison), local slopes & residuals.
  (d) Controlled depth comparison: PyTorch ToyCouncilLM at n_layers=2 vs n_layers=4.
  (e) Stale-cache KL reference scale vs corner-to-base and corner-to-corner KL on same 32 tokens.
  (f) Exact LoRA bank byte accounting (per module, 1 corner, and full 3-corner bank).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from kgirl.tauls import chaos

from .addressing import sample_simplex_addresses
from .basin import BASE_CORPUS, CORNER_CORPORA
from .fpc import estimate_d2_and_s
from .torch_council import (
    DEFAULT_QWEN4_DIR,
    _blend_deltas,
    _delta_frobenius,
    _forward_with_trajectory,
    _kl_div_continuation,
    _load_toy_council_cls,
    _rigidity_matrix,
    encode_ascii,
    measure_basin_and_convexity_torch,
    train_three_corners_torch,
)

CAP_SWEEP_GRID: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.28, 0.30, 0.45, 0.65, 1.0)
RIGIDITY_SEEDS: tuple[float, ...] = (0.3712, 0.4159, 0.5173, 0.6180, 0.7321)
SCALING_RADII: tuple[float, ...] = (0.01, 0.02, 0.04, 0.08, 0.16)


def _fresh_continuation_probs(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    cont_ids: torch.Tensor,
    deltas: dict[str, torch.Tensor] | None,
) -> torch.Tensor:
    with torch.no_grad():
        if deltas is None:
            model.clear_deltas()
        else:
            model.apply_delta_dict(deltas)
        kv = model.new_cache()
        model(prefix_ids, cache=kv)
        logits = model(cont_ids, cache=kv)["logits"].double()
        return F.softmax(logits, dim=-1)


def _kl_probs(p_ref: torch.Tensor, p_cur: torch.Tensor) -> float:
    log_ref = torch.log(p_ref.clamp_min(1e-30))
    log_cur = torch.log(p_cur.clamp_min(1e-30))
    return float((p_ref * (log_ref - log_cur)).sum(dim=-1).mean().item())


def _rigidity_margins(rig: dict[str, Any]) -> dict[str, Any]:
    mat = rig["nll_matrix"]
    per_task: dict[str, dict[str, float]] = {}
    margins: list[float] = []
    for c in range(3):
        diag = float(mat[f"active_c{c}"][f"task_c{c}"])
        offs = [float(mat[f"active_c{o}"][f"task_c{c}"]) for o in range(3) if o != c]
        best_off = min(offs)
        margin = best_off - diag
        margins.append(margin)
        per_task[f"task_c{c}"] = {
            "diag": round(diag, 6),
            "best_off_diag": round(best_off, 6),
            "margin": round(margin, 6),
        }
    return {
        "per_task": per_task,
        "min_margin": round(min(margins), 6),
        "mean_margin": round(float(np.mean(margins)), 6),
        "max_margin": round(max(margins), 6),
        "c0_minus_c2_on_c0": round(
            float(mat["active_c2"]["task_c0"]) - float(mat["active_c0"]["task_c0"]), 6
        ),
        "all_three_diagonals_strict": bool(rig["all_three_diagonals_strictly_lowest"]),
    }


def _fit_loglog_and_residuals(
    radii: tuple[float, ...],
    kls: list[float],
) -> dict[str, Any]:
    x = np.log(np.asarray(radii, dtype=np.float64))
    y = np.log(np.asarray(kls, dtype=np.float64))
    slope, intercept = np.polyfit(x, y, 1)
    y_hat = slope * x + intercept
    res = y - y_hat
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss_res = float(np.sum(res ** 2))
    r2 = 1.0 - (ss_res / max(ss_tot, 1e-30))

    # Compare against fixed pure quadratic (s = 2.0).
    a_quad = float(np.mean(y - 2.0 * x))
    res_quad = y - (a_quad + 2.0 * x)

    local_slopes = []
    for i in range(len(radii) - 1):
        ls = float((y[i + 1] - y[i]) / (x[i + 1] - x[i]))
        local_slopes.append({
            "pair": f"{radii[i]}->{radii[i + 1]}",
            "local_slope": round(ls, 6),
            "kl_ratio": round(float(kls[i + 1] / max(kls[i], 1e-30)), 6),
        })

    pred_from_top_r001 = float(kls[-1] / ((radii[-1] / radii[0]) ** 2))
    return {
        "kl_by_scale": {str(r): float(f"{k:.10e}") for r, k in zip(radii, kls)},
        "ols_slope_s": round(float(slope), 6),
        "ols_intercept": round(float(intercept), 6),
        "ols_r2": round(float(r2), 8),
        "ols_log_residuals": {str(r): round(float(v), 6) for r, v in zip(radii, res)},
        "ols_max_abs_log_residual": round(float(np.max(np.abs(res))), 6),
        "fixed_s2_log_residuals": {str(r): round(float(v), 6) for r, v in zip(radii, res_quad)},
        "fixed_s2_max_abs_log_residual": round(float(np.max(np.abs(res_quad))), 6),
        "pure_quad_pred_at_r001_from_r016": float(f"{pred_from_top_r001:.10e}"),
        "measured_over_pred_at_r001": round(float(kls[0] / max(pred_from_top_r001, 1e-30)), 6),
        "local_slopes": local_slopes,
    }


def _measure_scaling_and_d2(
    model: torch.nn.Module,
    corners: list[dict[str, torch.Tensor]],
    probe_ids: torch.Tensor,
    prefix_ids: torch.Tensor,
    cont_ids: torch.Tensor,
    *,
    dtype: torch.dtype,
    stream_tag: str,
) -> dict[str, Any]:
    """Measure D2 on MLP trajectory and KL(r) scaling across ``SCALING_RADII``."""
    model.to(dtype=dtype)
    cast_corners = [{k: v.to(dtype=dtype) for k, v in c.items()} for c in corners]
    active_blend = _blend_deltas(cast_corners, (0.6, 0.26666666666666666, 0.13333333333333333))
    model.apply_delta_dict(active_blend)

    _logits, traj = _forward_with_trajectory(model, probe_ids[:, :48])
    dim_info = estimate_d2_and_s(traj, target_d=3.0)

    mod_names = sorted(active_blend.keys())
    unit_noise: dict[str, torch.Tensor] = {}
    sq_sum = 0.0
    for mname in mod_names:
        sh = tuple(active_blend[mname].shape)
        arr = chaos.normal(int(np.prod(sh)), 0.551, chaos.stream_id(stream_tag, f"s_dir.{mname}")).reshape(sh)
        unit_noise[mname] = torch.from_numpy(arr.astype(np.float64)).to(dtype=dtype)
        sq_sum += float(np.sum(arr * arr))
    norm_total = max(float(np.sqrt(sq_sum)), 1e-12)
    unit_noise = {k: v / norm_total for k, v in unit_noise.items()}

    with torch.no_grad():
        ref_kv = model.new_cache()
        model(prefix_ids, cache=ref_kv)
        ref_logits = model(cont_ids, cache=ref_kv)["logits"].to(dtype=torch.float64)
        ref_probs = F.softmax(ref_logits, dim=-1)

    kls: list[float] = []
    for r in SCALING_RADII:
        perturbed = {k: active_blend[k] + (r * unit_noise[k]) for k in mod_names}
        model.apply_delta_dict(perturbed)
        with torch.no_grad():
            kv = model.new_cache()
            model(prefix_ids, cache=kv)
            cur_logits = model(cont_ids, cache=kv)["logits"].to(dtype=torch.float64)
            cur_probs = F.softmax(cur_logits, dim=-1)
            kls.append(max(1e-30, _kl_probs(ref_probs, cur_probs)))

    model.apply_delta_dict(active_blend)
    return {
        "dtype": str(dtype),
        "d2_info": dim_info,
        "scaling": _fit_loglog_and_residuals(SCALING_RADII, kls),
    }


def _lora_bank_accounting(model: torch.nn.Module) -> dict[str, Any]:
    mods = model.lora_modules()
    rank = int(model.cfg.lora_rank)
    per_mod: dict[str, dict[str, int]] = {}
    one_corner_params = 0
    for name in sorted(mods):
        m = mods[name]
        p_cnt = rank * (int(m.in_features) + int(m.out_features))
        one_corner_params += p_cnt
        per_mod[name] = {
            "in_features": int(m.in_features),
            "out_features": int(m.out_features),
            "rank": rank,
            "lora_params_one_corner": p_cnt,
            "bf16_bytes_one_corner": p_cnt * 2,
        }
    return {
        "lora_target_count": len(mods),
        "one_corner_params": one_corner_params,
        "one_corner_bytes": {
            "bf16": one_corner_params * 2,
            "fp32": one_corner_params * 4,
            "fp64": one_corner_params * 8,
        },
        "three_corner_bank_params": one_corner_params * 3,
        "three_corner_bank_bytes": {
            "bf16": one_corner_params * 3 * 2,
            "fp32": one_corner_params * 3 * 4,
            "fp64": one_corner_params * 3 * 8,
        },
        "adapter_rank_bytes_helper_means": "ONE corner (matches ToyCouncilLM.adapter_rank_bytes(dtype_bytes=2) == 57344)",
        "adapter_rank_bytes_reported": int(model.adapter_rank_bytes(dtype_bytes=2)),
        "scalar_address_bytes_2_layers": int(model.cfg.lora_last_n_layers) * 3 * 8,
        "per_module": per_mod,
    }


def run_followup_measurements(
    *,
    qwen4_dir: Path = DEFAULT_QWEN4_DIR,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    ToyConfig, ToyCouncilLM, _KVCache = _load_toy_council_cls(qwen4_dir)

    cfg4 = ToyConfig()  # n_layers=4, d_model=128, n_heads=4, d_ff=384, rank=8, last_n_layers=2
    model4 = ToyCouncilLM(cfg4)
    model4.eval()
    probe_ids = encode_ascii(BASE_CORPUS[:128], cfg4.vocab_size)
    prefix_ids, cont_ids = probe_ids[:, :64], probe_ids[:, 64:96]

    # Train 4-layer corners once (unclamped) for cap sweep + once at 0.15 for exact reference.
    unclamped4, _ = train_three_corners_torch(model4, steps=80, lr=0.03, max_corner_frob=None)

    # (a) Refined F1 Frobenius cap sweep & quadratic fit of 1 - min_stat_cos.
    cap_rows: list[dict[str, Any]] = []
    for cap in CAP_SWEEP_GRID:
        scaled = []
        for c_del in unclamped4:
            fn = _delta_frobenius(c_del)
            factor = min(1.0, cap / max(fn, 1e-12))
            scaled.append({k: v * factor for k, v in c_del.items()})
        b = measure_basin_and_convexity_torch(model4, scaled)
        r = _rigidity_matrix(model4, scaled, corpus_slice=slice(0, 128))
        rm = _rigidity_margins(r)
        min_sc = min(v["stat_cosine"] for v in b["corners"].values())
        one_minus = 1.0 - min_sc
        cap_rows.append({
            "max_corner_frob": cap,
            "f1_pass": b["f1_pass"],
            "min_stat_cos": round(min_sc, 6),
            "one_minus_min_stat_cos": round(one_minus, 8),
            "one_minus_over_cap_sq": round(one_minus / (cap * cap), 6),
            "min_delta_cos": min(v["cosine_to_base"] for v in b["corners"].values()),
            "max_svd_rel_err": max(v["max_svd_rel_err"] for v in b["corners"].values()),
            "max_path_barrier": b["max_path_barrier"],
            "c0_beats_c2_on_c0": r["c0_beats_c2_on_c0"],
            "all_three_diagonals_strict": rm["all_three_diagonals_strict"],
            "min_diag_margin": rm["min_margin"],
            "simultaneous_f1_and_all_diagonals": b["f1_pass"] and rm["all_three_diagonals_strict"],
        })

    caps_arr = np.asarray([row["max_corner_frob"] for row in cap_rows], dtype=np.float64)
    y_om = np.asarray([row["one_minus_min_stat_cos"] for row in cap_rows], dtype=np.float64)
    # Fit pure y = a * cap^2 over the whole sweep and over <= 0.45.
    a_pure = float(np.sum((caps_arr ** 2) * y_om) / np.sum(caps_arr ** 4))
    y_hat_pure = a_pure * (caps_arr ** 2)
    r2_pure = 1.0 - float(np.sum((y_om - y_hat_pure) ** 2) / np.sum((y_om - y_om.mean()) ** 2))
    crossing_pure = float(np.sqrt(0.02 / max(a_pure, 1e-30)))
    # Linear interpolation between adjacent caps bracketing stat_cos = 0.98 (1 - stat_cos = 0.02).
    interp_crossing = None
    for i in range(len(cap_rows) - 1):
        y0, y1 = cap_rows[i]["one_minus_min_stat_cos"], cap_rows[i + 1]["one_minus_min_stat_cos"]
        if y0 <= 0.02 <= y1:
            c0, c1 = cap_rows[i]["max_corner_frob"], cap_rows[i + 1]["max_corner_frob"]
            t = (0.02 - y0) / max(y1 - y0, 1e-30)
            interp_crossing = round(float(c0 + t * (c1 - c0)), 6)
            break

    section_a = {
        "rows": cap_rows,
        "quadratic_fit_y_eq_a_cap2": {
            "a": round(a_pure, 6),
            "r2": round(r2_pure, 6),
            "predicted_cap_at_stat_cos_098": round(crossing_pure, 6),
            "max_abs_residual": round(float(np.max(np.abs(y_om - y_hat_pure))), 6),
        },
        "linear_interpolated_crossing_098": interp_crossing,
        "crossing_description": "smooth_threshold_crossing" if r2_pure >= 0.99 else "nonlinear_or_abrupt",
    }

    # (b) Address rigidity margins across 5 seeds at max_corner_frob=0.15.
    seed_rows: list[dict[str, Any]] = []
    for sd in RIGIDITY_SEEDS:
        m_s = ToyCouncilLM(ToyConfig(init_seed=sd))
        m_s.eval()
        c_s, tr_s = train_three_corners_torch(m_s, steps=80, lr=0.03, max_corner_frob=0.15)
        b_s = measure_basin_and_convexity_torch(m_s, c_s)
        rt_s = _rigidity_margins(_rigidity_matrix(m_s, c_s, corpus_slice=slice(0, 128)))
        rh_s = _rigidity_margins(_rigidity_margins_input := _rigidity_matrix(m_s, c_s, corpus_slice=slice(128, 256)))
        seed_rows.append({
            "seed": sd,
            "base_unchanged": bool(tr_s["base_weights_unchanged"]),
            "f1_pass": bool(b_s["f1_pass"]),
            "min_stat_cos": min(v["stat_cosine"] for v in b_s["corners"].values()),
            "max_svd_rel_err": max(v["max_svd_rel_err"] for v in b_s["corners"].values()),
            "max_path_barrier": b_s["max_path_barrier"],
            "train": rt_s,
            "heldout": rh_s,
        })
    all_train_margins = [
        v["margin"] for sr in seed_rows for v in sr["train"]["per_task"].values()
    ]
    all_held_margins = [
        v["margin"] for sr in seed_rows for v in sr["heldout"]["per_task"].values()
    ]
    section_b = {
        "max_corner_frob": 0.15,
        "seeds": list(RIGIDITY_SEEDS),
        "per_seed": seed_rows,
        "summary": {
            "f1_pass_count": sum(1 for r in seed_rows if r["f1_pass"]),
            "train_all_diag_strict_count": sum(1 for r in seed_rows if r["train"]["all_three_diagonals_strict"]),
            "heldout_all_diag_strict_count": sum(1 for r in seed_rows if r["heldout"]["all_three_diagonals_strict"]),
            "train_margin_min": round(min(all_train_margins), 6),
            "train_margin_mean": round(float(np.mean(all_train_margins)), 6),
            "train_margin_max": round(max(all_train_margins), 6),
            "heldout_margin_min": round(min(all_held_margins), 6),
            "heldout_margin_mean": round(float(np.mean(all_held_margins)), 6),
            "heldout_margin_max": round(max(all_held_margins), 6),
        },
    }

    # Prepare reference 0.15-capped 4-layer corners for (c), (d), (e).
    corners4 = []
    for c_del in unclamped4:
        fn = _delta_frobenius(c_del)
        factor = min(1.0, 0.15 / max(fn, 1e-12))
        corners4.append({k: v * factor for k, v in c_del.items()})

    # (c) F3 KL(r) scaling in float32 vs float64 on identical 4-layer corners.
    m4_f32 = ToyCouncilLM(cfg4)
    m4_f32.eval()
    f3_f32 = _measure_scaling_and_d2(
        m4_f32, corners4, probe_ids, prefix_ids, cont_ids,
        dtype=torch.float32, stream_tag="fboy_torch",
    )
    m4_f64 = ToyCouncilLM(cfg4)
    m4_f64.eval()
    f3_f64 = _measure_scaling_and_d2(
        m4_f64, corners4, probe_ids, prefix_ids, cont_ids,
        dtype=torch.float64, stream_tag="fboy_torch",
    )
    section_c = {
        "float32": f3_f32,
        "float64": f3_f64,
        "interpretation": (
            "For smooth parameter displacement r from the reference model, KL(r) ~ (r^2 / 2) v^T F v "
            "gives s -> 2.0 by Taylor expansion. Thus s ≈ 2 is an expected sanity check and weak evidence "
            "for FboY specifically."
        ),
    }

    # (d) Controlled depth comparison: n_layers=2 vs n_layers=4, everything else fixed, float64.
    cfg2 = ToyConfig(n_layers=2)  # same d_model=128, n_heads=4, d_ff=384, rank=8, lora_last_n_layers=2, seed=0.3712
    m2 = ToyCouncilLM(cfg2)
    m2.eval()
    corners2, _ = train_three_corners_torch(m2, steps=80, lr=0.03, max_corner_frob=0.15)
    b2 = measure_basin_and_convexity_torch(m2, corners2)
    rt2 = _rigidity_margins(_rigidity_matrix(m2, corners2, corpus_slice=slice(0, 128)))
    rh2 = _rigidity_margins(_rigidity_matrix(m2, corners2, corpus_slice=slice(128, 256)))
    f3_2L = _measure_scaling_and_d2(
        m2, corners2, probe_ids, prefix_ids, cont_ids,
        dtype=torch.float64, stream_tag="fboy_torch_2L",
    )
    b4 = measure_basin_and_convexity_torch(m4_f32, corners4)
    rt4 = _rigidity_margins(_rigidity_matrix(m4_f32, corners4, corpus_slice=slice(0, 128)))
    rh4 = _rigidity_margins(_rigidity_matrix(m4_f32, corners4, corpus_slice=slice(128, 256)))

    section_d = {
        "confound_note": (
            "With lora_last_n_layers=2 held fixed, n_layers=2 adapts 2/2 (100%) of layers while "
            "n_layers=4 adapts 2/4 (50%) of layers."
        ),
        "n_layers_2": {
            "f1_pass": b2["f1_pass"],
            "min_stat_cos": min(v["stat_cosine"] for v in b2["corners"].values()),
            "max_svd_rel_err": max(v["max_svd_rel_err"] for v in b2["corners"].values()),
            "max_path_barrier": b2["max_path_barrier"],
            "train_rigidity": rt2,
            "heldout_rigidity": rh2,
            "d2": f3_2L["d2_info"]["d2"],
            "d2_delta": f3_2L["d2_info"]["delta"],
            "d2_n_points": f3_2L["d2_info"]["n_points"],
            "d2_bins_used": f3_2L["d2_info"]["bins_used"],
            "scaling_float64": f3_2L["scaling"],
        },
        "n_layers_4": {
            "f1_pass": b4["f1_pass"],
            "min_stat_cos": min(v["stat_cosine"] for v in b4["corners"].values()),
            "max_svd_rel_err": max(v["max_svd_rel_err"] for v in b4["corners"].values()),
            "max_path_barrier": b4["max_path_barrier"],
            "train_rigidity": rt4,
            "heldout_rigidity": rh4,
            "d2": f3_f64["d2_info"]["d2"],
            "d2_delta": f3_f64["d2_info"]["delta"],
            "d2_n_points": f3_f64["d2_info"]["n_points"],
            "d2_bins_used": f3_f64["d2_info"]["bins_used"],
            "scaling_float64": f3_f64["scaling"],
        },
    }

    # (e) Stale-cache KL reference scale on the EXACT same 32 continuation tokens (float64).
    m4_e = ToyCouncilLM(cfg4).double()
    m4_e.eval()
    c4_d = [{k: v.double() for k, v in c.items()} for c in corners4]
    p_base = _fresh_continuation_probs(m4_e, prefix_ids, cont_ids, None)
    p_corners = [_fresh_continuation_probs(m4_e, prefix_ids, cont_ids, c) for c in c4_d]

    simplex = sample_simplex_addresses(n_steps=4)
    stale_simplex_kls: list[float] = []
    for addr in simplex:
        blended = _blend_deltas(c4_d, addr.weights)
        # Prefix built with base (empty deltas), swap to blended address, eval 32 cont tokens.
        m4_e.clear_deltas()
        with torch.no_grad():
            kv = m4_e.new_cache()
            m4_e(prefix_ids, cache=kv)
            m4_e.apply_delta_dict(blended)
            logits = m4_e(cont_ids, cache=kv)["logits"].double()
            cur_p = F.softmax(logits, dim=-1)
        stale_simplex_kls.append(_kl_probs(p_base, cur_p))

    stale_corner_kls: dict[str, float] = {}
    for ci in range(3):
        m4_e.clear_deltas()
        with torch.no_grad():
            kv = m4_e.new_cache()
            m4_e(prefix_ids, cache=kv)
            m4_e.apply_delta_dict(c4_d[ci])
            logits = m4_e(cont_ids, cache=kv)["logits"].double()
            cur_p = F.softmax(logits, dim=-1)
        stale_corner_kls[f"base_to_c{ci}"] = round(_kl_probs(p_base, cur_p), 8)

    fresh_base_vs_corner: dict[str, float] = {}
    for ci in range(3):
        fresh_base_vs_corner[f"KL(base||c{ci})"] = round(_kl_probs(p_base, p_corners[ci]), 8)
        fresh_base_vs_corner[f"KL(c{ci}||base)"] = round(_kl_probs(p_corners[ci], p_base), 8)

    fresh_corner_vs_corner: dict[str, float] = {}
    for i in range(3):
        for j in range(3):
            if i != j:
                fresh_corner_vs_corner[f"KL(c{i}||c{j})"] = round(_kl_probs(p_corners[i], p_corners[j]), 8)

    mean_stale = float(np.mean(stale_simplex_kls))
    max_stale = float(np.max(stale_simplex_kls))
    mean_bc = float(np.mean(list(fresh_base_vs_corner.values())))
    mean_cc = float(np.mean(list(fresh_corner_vs_corner.values())))
    section_e = {
        "eval_tokens": int(cont_ids.shape[1]),
        "dtype": "torch.float64",
        "stale_simplex_mean_kl": round(mean_stale, 8),
        "stale_simplex_max_kl": round(max_stale, 8),
        "stale_base_to_corner_kl": stale_corner_kls,
        "fresh_base_vs_corner_kl": fresh_base_vs_corner,
        "fresh_corner_vs_corner_kl": fresh_corner_vs_corner,
        "reference_means": {
            "mean_fresh_base_vs_corner": round(mean_bc, 8),
            "mean_fresh_corner_vs_corner": round(mean_cc, 8),
        },
        "ratios": {
            "stale_mean_over_fresh_base_vs_corner_mean": round(mean_stale / max(mean_bc, 1e-30), 6),
            "stale_mean_over_fresh_corner_vs_corner_mean": round(mean_stale / max(mean_cc, 1e-30), 6),
            "stale_max_over_fresh_corner_vs_corner_mean": round(max_stale / max(mean_cc, 1e-30), 6),
        },
    }

    # (f) Exact LoRA bank byte accounting.
    section_f = _lora_bank_accounting(model4)

    report: dict[str, Any] = {
        "schema": "kgirl.fboy.torch_council.followup/v1",
        "evidence_level": "L0 (random-init toy model, CPU-only PyTorch, ChaosRNG, :8082 untouched)",
        "scope_warning": "All results are on a random-init ToyCouncilLM; nothing here shows transfer to a trained model.",
        "f4_note": "F4 has tautology=True and is an implementation check only, with no evidential weight.",
        "f6_status": "DEFERRED",
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "a_f1_cap_sweep": section_a,
        "b_rigidity_margins_5_seeds": section_b,
        "c_f3_scaling_float64": section_c,
        "d_depth_2_vs_4_layers": section_d,
        "e_stale_cache_kl_reference": section_e,
        "f_lora_bank_bytes": section_f,
    }
    encoded = json.dumps(report, indent=2, sort_keys=True)
    report["report_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_followup_measurements(), indent=2, sort_keys=True))
