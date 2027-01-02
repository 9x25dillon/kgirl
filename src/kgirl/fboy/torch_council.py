"""CPU-only PyTorch ToyCouncilLM validation harness for FboY (Phases F1-F5).

Evaluates whether FboY's ``f1_pass`` and ``address_rigidity`` hold simultaneously on
``council_v2.lm.ToyCouncilLM`` with full autograd backprop through attention (RoPE +
causal mask) and SwiGLU MLP, and measures whether scaling exponent ``s ≈ 2.0`` emerges
in the 4-layer Transformer.

Constraints:
- Runs strictly on CPU so ``:8082`` GPU VRAM is left untouched.
- Imports ``~/Qwen4`` (or ``KGIRL_QWEN4_ROOT``) read-only; never modifies Qwen4 files.
- Uses ``kgirl.tauls.chaos`` (ChaosRNG) exclusively for adapter initialization and probes.
- Never weakens ``BasinThresholds``.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from kgirl.paths import QWEN4_ROOT
from kgirl.tauls import chaos

from .addressing import Address, sample_simplex_addresses
from .basin import BASE_CORPUS, CORNER_CORPORA, BasinThresholds
from .fpc import estimate_d2_and_s, null_space_damp, run_fpc_cycle
from .self_model import ObservationOperatorP, SelfModel

DEFAULT_QWEN4_DIR = QWEN4_ROOT


def _load_toy_council_cls(qwen4_dir: Path = DEFAULT_QWEN4_DIR):
    """Import ``ToyConfig`` and ``ToyCouncilLM`` read-only from ``qwen4_dir``."""
    p = str(qwen4_dir)
    if p not in sys.path:
        sys.path.insert(0, p)
    from council_v2.lm import KVCache, ToyConfig, ToyCouncilLM

    return ToyConfig, ToyCouncilLM, KVCache


def encode_ascii(text: str, vocab_size: int = 96) -> torch.Tensor:
    """Encode printable ASCII characters into ``[0, vocab_size)`` IDs."""
    ids = [max(0, min(vocab_size - 1, ord(c) - 32)) for c in text]
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.reshape(-1), b.reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom <= 1e-12:
        return 1.0 if float(np.linalg.norm(af - bf)) <= 1e-12 else 0.0
    return float(np.dot(af, bf) / denom)


def _params_sha256(model: torch.nn.Module) -> str:
    """Deterministic SHA-256 over all frozen base parameters."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _kv_digest(cache: Any) -> str:
    h = hashlib.sha256()
    for tensor_list in (cache.k, cache.v):
        for t in tensor_list:
            if t is not None:
                h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _delta_frobenius(deltas: dict[str, torch.Tensor]) -> float:
    total_sq = sum(float(torch.sum(t.detach().double() ** 2).item()) for t in deltas.values())
    return float(np.sqrt(total_sq))


def _blend_deltas(
    corners: list[dict[str, torch.Tensor]],
    weights: tuple[float, float, float],
) -> dict[str, torch.Tensor]:
    names = sorted(corners[0].keys())
    out: dict[str, torch.Tensor] = {}
    for name in names:
        acc = (
            float(weights[0]) * corners[0][name]
            + float(weights[1]) * corners[1][name]
            + float(weights[2]) * corners[2][name]
        )
        out[name] = acc
    return out


def _kl_div_continuation(
    model: torch.nn.Module,
    prefix_ids: torch.Tensor,
    cont_ids: torch.Tensor,
    ref_probs: torch.Tensor,
    *,
    carry_cache: Any | None = None,
) -> float:
    """Measure mean KL(ref || cur) over ``cont_ids`` in float64, reusing ``carry_cache`` if given."""
    with torch.no_grad():
        if carry_cache is None:
            kv = model.new_cache()
            model(prefix_ids, cache=kv)
        else:
            kv = carry_cache
        logits = model(cont_ids, cache=kv)["logits"].to(dtype=torch.float64)
        ref_d = ref_probs.to(dtype=torch.float64)
        log_cur = F.log_softmax(logits, dim=-1)
        log_ref = torch.log(ref_d.clamp_min(1e-30))
        kl = (ref_d * (log_ref - log_cur)).sum(dim=-1).mean()
    return float(kl.item())


def _forward_with_trajectory(
    model: torch.nn.Module,
    ids: torch.Tensor,
) -> tuple[torch.Tensor, np.ndarray]:
    """Capture per-layer MLP output activation trajectory across all layers and tokens."""
    traj_points: list[np.ndarray] = []
    with torch.no_grad():
        x = model.tok_emb(ids)
        traj_points.append(x[0].mean(dim=0).cpu().numpy())
        for blk in model.blocks:
            x, f_out = blk(x, cache=None, pos_offset=0)
            arr = f_out[0].cpu().numpy()
            for t in range(arr.shape[0]):
                traj_points.append(arr[t])
        h = model.final_norm(x)
        logits = model.lm_head(h)
    return logits, np.stack(traj_points, axis=0).astype(np.float64)


def train_three_corners_torch(
    model: torch.nn.Module,
    *,
    steps: int = 80,
    lr: float = 0.03,
    weight_decay: float = 0.0,
    max_corner_frob: float | None = 0.15,
    seq_len: int = 128,
    corner_indices: tuple[int, ...] = (0, 1, 2),
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    """Train low-rank LoRA corner adapters via full autograd backprop on CPU."""
    for p in model.parameters():
        p.requires_grad_(False)
    model.clear_deltas()
    base_before = _params_sha256(model)

    mods = model.lora_modules()
    mod_names = sorted(mods.keys())
    rank = int(model.cfg.lora_rank)
    scale = float(model.cfg.lora_alpha) / max(1, rank)
    seed = float(model.cfg.init_seed)

    corners: list[dict[str, torch.Tensor]] = []
    train_summary: dict[str, Any] = {}

    for c_idx in corner_indices:
        model.clear_deltas()
        ids = encode_ascii(CORNER_CORPORA[c_idx][:seq_len], model.cfg.vocab_size)
        x_in = ids[:, :-1]
        y_tgt = ids[:, 1:]
        nll_before = model.nll(ids)

        # Low-rank factors initialized strictly via ChaosRNG (B=0 starts at exact base).
        a_params: dict[str, torch.nn.Parameter] = {}
        b_params: dict[str, torch.nn.Parameter] = {}
        opt_params: list[torch.nn.Parameter] = []
        handles = []

        for mname in mod_names:
            m = mods[mname]
            a_arr = chaos.normal(
                rank * m.in_features,
                seed,
                chaos.stream_id("fboy_torch", f"c{c_idx}.{mname}.A"),
            ).reshape(rank, m.in_features) * 0.02
            p_a = torch.nn.Parameter(torch.from_numpy(a_arr.astype(np.float32)))
            p_b = torch.nn.Parameter(torch.zeros(m.out_features, rank, dtype=torch.float32))
            a_params[mname] = p_a
            b_params[mname] = p_b
            opt_params.extend([p_a, p_b])

            def _make_hook(pa: torch.nn.Parameter, pb: torch.nn.Parameter, sc: float):
                def _hook(_mod: torch.nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                    # F.linear(x, W + sc * B @ A) == F.linear(x, W) + F.linear(x, sc * B @ A)
                    delta_w = sc * (pb @ pa)
                    return out + F.linear(inp[0], delta_w)

                return _hook

            handles.append(m.register_forward_hook(_make_hook(p_a, p_b, scale)))

        opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=weight_decay)
        loss_first = 0.0
        loss_last = 0.0
        try:
            for step in range(steps):
                opt.zero_grad(set_to_none=True)
                logits = model(x_in)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, model.cfg.vocab_size), y_tgt.reshape(-1))
                if step == 0:
                    loss_first = float(loss.item())
                loss.backward()
                opt.step()
                loss_last = float(loss.item())
        finally:
            for h in handles:
                h.remove()

        raw_deltas: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for mname in mod_names:
                raw_deltas[mname] = (scale * (b_params[mname] @ a_params[mname])).detach().clone()

        raw_frob = _delta_frobenius(raw_deltas)
        if max_corner_frob is not None and raw_frob > max_corner_frob and raw_frob > 1e-12:
            clamp = max_corner_frob / raw_frob
            deltas = {k: v * clamp for k, v in raw_deltas.items()}
        else:
            deltas = raw_deltas

        corners.append(deltas)
        model.apply_delta_dict(deltas)
        nll_after = model.nll(ids)
        train_summary[f"corner_{c_idx}"] = {
            "nll_before": round(nll_before, 6),
            "nll_train_start": round(loss_first, 6),
            "nll_train_end_unclamped": round(loss_last, 6),
            "nll_after_capped": round(nll_after, 6),
            "nll_improved": nll_after < nll_before,
            "raw_frob_norm": round(raw_frob, 6),
            "capped_frob_norm": round(_delta_frobenius(deltas), 6),
            "rank": rank,
            "targets": len(mod_names),
        }

    model.clear_deltas()
    base_after = _params_sha256(model)
    train_summary["base_weights_unchanged"] = base_before == base_after
    return corners, train_summary


def measure_basin_and_convexity_torch(
    model: torch.nn.Module,
    corners: list[dict[str, torch.Tensor]],
    *,
    thresholds: BasinThresholds = BasinThresholds(),
) -> dict[str, Any]:
    """Measure Resonant Council basin bounds and 11-point linear path barriers on ``ToyCouncilLM``."""
    mods = model.lora_modules()
    mod_names = sorted(mods.keys())
    probe_ids = encode_ascii(BASE_CORPUS[:128], model.cfg.vocab_size)

    with torch.no_grad():
        model.clear_deltas()
        base_nll = model.nll(probe_ids)
        base_psi = model(probe_ids[:, :-1], return_stats=True)["psi"].cpu().numpy().astype(np.float64)
        base_mats = {n: mods[n].base.weight.detach().cpu().numpy().astype(np.float64) for n in mod_names}
        base_flat = np.concatenate([base_mats[n].reshape(-1) for n in mod_names])
        base_svals = {
            n: np.linalg.svd(base_mats[n], compute_uv=False)[: thresholds.topk_svd] for n in mod_names
        }

        corner_reports: dict[str, Any] = {}
        for c_idx in range(3):
            c_del = corners[c_idx]
            model.apply_delta_dict(c_del)
            eff_mats = {
                n: base_mats[n] + c_del[n].detach().cpu().numpy().astype(np.float64) for n in mod_names
            }
            eff_flat = np.concatenate([eff_mats[n].reshape(-1) for n in mod_names])
            cos_w = _cosine_np(base_flat, eff_flat)
            frob = _delta_frobenius(c_del)
            psi_c = model(probe_ids[:, :-1], return_stats=True)["psi"].cpu().numpy().astype(np.float64)
            stat_cos = _cosine_np(base_psi, psi_c)

            svd_errs = {}
            for n in mod_names:
                s_eff = np.linalg.svd(eff_mats[n], compute_uv=False)[: thresholds.topk_svd]
                err = float(np.linalg.norm(s_eff - base_svals[n]) / max(np.linalg.norm(base_svals[n]), 1e-12))
                svd_errs[n] = err
            max_svd_rel = max(svd_errs.values())
            mean_svd_rel = float(np.mean(list(svd_errs.values())))
            worst_svd_mod = max(svd_errs, key=lambda k: svd_errs[k])

            corner_reports[f"corner_{c_idx}"] = {
                "cosine_to_base": round(cos_w, 6),
                "frobenius_norm": round(frob, 6),
                "stat_cosine": round(stat_cos, 6),
                "max_svd_rel_err": round(max_svd_rel, 6),
                "mean_svd_rel_err": round(mean_svd_rel, 6),
                "worst_svd_module": worst_svd_mod,
                "passes_basin": (
                    cos_w >= thresholds.min_delta_cosine
                    and frob <= thresholds.max_frob_norm
                    and stat_cos >= thresholds.min_stat_cosine
                    and max_svd_rel <= thresholds.max_svd_rel_err
                ),
            }

        c_vecs = [
            np.concatenate([corners[c][n].detach().cpu().numpy().reshape(-1) for n in mod_names])
            for c in range(3)
        ]
        pairwise_corner_cos = {
            "c0_c1": round(_cosine_np(c_vecs[0], c_vecs[1]), 6),
            "c0_c2": round(_cosine_np(c_vecs[0], c_vecs[2]), 6),
            "c1_c2": round(_cosine_np(c_vecs[1], c_vecs[2]), 6),
        }

        pair_barriers: dict[str, float] = {}
        alphas = np.linspace(0.0, 1.0, 11)
        for a, b in ((0, 1), (0, 2), (1, 2)):
            model.apply_delta_dict(corners[a])
            la = model.nll(probe_ids)
            model.apply_delta_dict(corners[b])
            lb = model.nll(probe_ids)
            worst_barrier = 0.0
            for al in alphas:
                w = [0.0, 0.0, 0.0]
                w[a] = float(1.0 - al)
                w[b] = float(al)
                model.apply_delta_dict(_blend_deltas(corners, (w[0], w[1], w[2])))
                lm = model.nll(probe_ids)
                worst_barrier = max(worst_barrier, lm - ((1.0 - float(al)) * la + float(al) * lb))
            pair_barriers[f"c{a}_c{b}"] = round(float(worst_barrier), 6)

    max_barrier = max(pair_barriers.values())
    all_corners_in_basin = all(v["passes_basin"] for v in corner_reports.values())
    convex_within_eta = max_barrier <= thresholds.max_path_barrier

    stacked = np.stack(c_vecs, axis=0)
    centered = stacked - stacked.mean(axis=0, keepdims=True)
    hull_rank = int(np.linalg.matrix_rank(centered, tol=1e-6))

    return {
        "base_nll": round(base_nll, 6),
        "corners": corner_reports,
        "pairwise_corner_cosine": pairwise_corner_cos,
        "corner_hull_dimension": hull_rank,
        "pairwise_11pt_path_barriers": pair_barriers,
        "max_path_barrier": round(max_barrier, 6),
        "eta_threshold": thresholds.max_path_barrier,
        "all_corners_in_basin": all_corners_in_basin,
        "convex_within_eta": convex_within_eta,
        "f1_pass": all_corners_in_basin and convex_within_eta,
    }


def _rigidity_matrix(
    model: torch.nn.Module,
    corners: list[dict[str, torch.Tensor]],
    *,
    corpus_slice: slice = slice(0, 128),
) -> dict[str, Any]:
    """Evaluate 3x3 cross-corner NLL matrix (lower diagonal = better address rigidity)."""
    matrix: dict[str, dict[str, float]] = {}
    for active_c in range(3):
        model.apply_delta_dict(corners[active_c])
        row: dict[str, float] = {}
        for task_c in range(3):
            ids = encode_ascii(CORNER_CORPORA[task_c][corpus_slice], model.cfg.vocab_size)
            row[f"task_c{task_c}"] = round(model.nll(ids), 6)
        matrix[f"active_c{active_c}"] = row

    c0_beats_c2_on_c0 = matrix["active_c0"]["task_c0"] < matrix["active_c2"]["task_c0"]
    all_diag_strict = all(
        matrix[f"active_c{c}"][f"task_c{c}"]
        < min(matrix[f"active_c{o}"][f"task_c{c}"] for o in range(3) if o != c)
        for c in range(3)
    )
    return {
        "nll_matrix": matrix,
        "c0_beats_c2_on_c0": c0_beats_c2_on_c0,
        "all_three_diagonals_strictly_lowest": all_diag_strict,
    }


def run_toy_council_fboy_suite(
    *,
    steps: int = 80,
    lr: float = 0.03,
    max_corner_frob: float | None = 0.15,
    sweep_frobs: tuple[float, ...] | None = (0.15, 0.30, 0.45, 0.65, 1.0),
    qwen4_dir: Path = DEFAULT_QWEN4_DIR,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute F1-F5 on CPU PyTorch ``ToyCouncilLM`` and return the sealed L0 report."""
    t_start = time.perf_counter()
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    ToyConfig, ToyCouncilLM, _KVCache = _load_toy_council_cls(qwen4_dir)

    cfg = ToyConfig()  # exact default: d_model=128, n_layers=4, n_heads=4, d_ff=384, rank=8, last_2_layers
    model = ToyCouncilLM(cfg)
    model.eval()
    base_sha = _params_sha256(model)

    # Train unconstrained once if sweeping; otherwise respect max_corner_frob.
    corners, train_rep = train_three_corners_torch(
        model, steps=steps, lr=lr, max_corner_frob=max_corner_frob
    )
    basin_rep = measure_basin_and_convexity_torch(model, corners)

    # F2: Base-3 simplex addressing, KV preservation, and 32-token stale-cache KL.
    simplex = sample_simplex_addresses(n_steps=4)
    probe_text = BASE_CORPUS[:128]
    probe_ids = encode_ascii(probe_text, cfg.vocab_size)
    prefix_ids, cont_ids = probe_ids[:, :64], probe_ids[:, 64:96]  # exact 32 continuation tokens

    with torch.no_grad():
        model.clear_deltas()
        base_kv = model.new_cache()
        model(prefix_ids, cache=base_kv)
        base_ref_probs = F.softmax(model(cont_ids, cache=base_kv)["logits"].to(dtype=torch.float64), dim=-1)

    contained_count = 0
    swap_latencies_us: list[float] = []
    stale_kls: list[float] = []
    kv_preserved_all = True
    for addr in simplex:
        model.clear_deltas()
        kv = model.new_cache()
        with torch.no_grad():
            model(prefix_ids, cache=kv)
        sig_before = _kv_digest(kv)
        len_before = kv.seq_len
        t0 = time.perf_counter()
        blended = _blend_deltas(corners, addr.weights)
        model.apply_delta_dict(blended)
        swap_latencies_us.append((time.perf_counter() - t0) * 1e6)
        kv_ok = (_kv_digest(kv) == sig_before) and (kv.seq_len == len_before)
        kv_preserved_all = kv_preserved_all and kv_ok
        if _delta_frobenius(blended) <= BasinThresholds().max_frob_norm:
            contained_count += 1
        # Reuse the base-built KV cache without rebuilding it (true stale-cache swap KL).
        stale_kls.append(
            _kl_div_continuation(model, prefix_ids, cont_ids, base_ref_probs, carry_cache=kv)
        )

    one_corner_bf16 = model.adapter_rank_bytes(dtype_bytes=2)
    addr_demo = Address.from_digits((0, 1, 2, 0))
    prune_demo = addr_demo.prune([1, 3], renormalise=True)
    f2_rep = {
        "simplex_addresses_tested": len(simplex),
        "contained_in_basin": contained_count,
        "all_contained": contained_count == len(simplex),
        "scalar_address_bytes_2_layers": cfg.lora_last_n_layers * 3 * 8,
        "one_corner_lora_bytes_bf16": one_corner_bf16,
        "three_corner_bank_bytes_bf16": one_corner_bf16 * 3,
        "mean_materialized_swap_latency_us": round(float(np.mean(swap_latencies_us)), 3),
        "stale_cache_eval_tokens": int(cont_ids.shape[1]),
        "max_stale_cache_kl": round(float(np.max(stale_kls)), 6),
        "mean_stale_cache_kl": round(float(np.mean(stale_kls)), 6),
        "kv_preserved_all_swaps": kv_preserved_all,
        "prune_demo": {
            "original": addr_demo.as_dict(),
            "pruned": prune_demo["address"].as_dict(),
            "raw_mass_before": round(prune_demo["raw_mass_before"], 6),
            "raw_mass_after": round(prune_demo["raw_mass_after"], 6),
            "magnitude_drop": round(prune_demo["magnitude_drop"], 6),
        },
    }

    # F3: Grassberger-Procaccia D2 over real 4-layer MLP trajectory + empirical scaling exponent s.
    active_blend = _blend_deltas(corners, addr_demo.weights)
    model.apply_delta_dict(active_blend)
    _logits, traj = _forward_with_trajectory(model, probe_ids[:, :48])

    # Measure KL(r) under isotropic ChaosRNG perturbations of total Frobenius norm r across all LoRA targets.
    s_scales = (0.01, 0.02, 0.04, 0.08, 0.16)
    mod_names = sorted(active_blend.keys())
    with torch.no_grad():
        ref_kv = model.new_cache()
        model(prefix_ids, cache=ref_kv)
        active_ref_probs = F.softmax(model(cont_ids, cache=ref_kv)["logits"].to(dtype=torch.float64), dim=-1)

    unit_noise: dict[str, torch.Tensor] = {}
    sq_sum = 0.0
    for mname in mod_names:
        sh = tuple(active_blend[mname].shape)
        arr = chaos.normal(int(np.prod(sh)), 0.551, chaos.stream_id("fboy_torch", f"s_dir.{mname}")).reshape(sh)
        unit_noise[mname] = torch.from_numpy(arr.astype(np.float32))
        sq_sum += float(np.sum(arr * arr))
    norm_total = max(float(np.sqrt(sq_sum)), 1e-12)
    unit_noise = {k: v / norm_total for k, v in unit_noise.items()}

    kl_scales: list[float] = []
    for r in s_scales:
        perturbed = {k: active_blend[k] + (r * unit_noise[k]) for k in mod_names}
        model.apply_delta_dict(perturbed)
        kl_scales.append(max(1e-12, _kl_div_continuation(model, prefix_ids, cont_ids, active_ref_probs)))
    model.apply_delta_dict(active_blend)

    # Also measure s relative to a single-layer direction vs full isotropic direction.
    dim_info = estimate_d2_and_s(traj, target_d=3.0, s_scales=s_scales, kl_by_scale=kl_scales)
    s_meas = float(dim_info["s_measured"] if dim_info["s_measured"] is not None else 0.0)

    # Run FPC commit and abort/rollback cycles on numpy views of active_blend.
    np_deltas = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in active_blend.items()}
    op_p = ObservationOperatorP(dim_in=16, dim_subspace=4, seed=0.271828)
    sm = SelfModel(op_p, initial_address=addr_demo.digits, initial_weights=addr_demo.weights)
    func_basis = np.eye(cfg.d_model, 3, dtype=np.float64)
    res_dirs = chaos.normal(cfg.d_model * 2, 0.77, chaos.stream_id("fboy_torch", "res_dirs")).reshape(
        cfg.d_model, 2
    )
    residual = chaos.normal(cfg.d_model, 0.88, chaos.stream_id("fboy_torch", "residual"))
    local_cohs = [0.99, 0.96, 0.97]
    entropy_before = model.nll(probe_ids)

    fpc_commit = run_fpc_cycle(
        live_deltas=np_deltas,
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
        "kl_by_scale": {str(r): float(f"{k:.8e}") for r, k in zip(s_scales, kl_scales)},
        "commit_cycle": fpc_commit.as_dict(),
        "abort_cycle_status": fpc_abort.status,
        "abort_restored_self_model_exact": rollback_exact,
    }

    # F4: Self-model P convergence (<= 2 iters) & repeat drift.
    sm_test = SelfModel(op_p)
    max_iters_seen = 0
    for step_i in range(5):
        v = chaos.normal(16, 0.42, chaos.stream_id("fboy_torch", f"sm_obs_{step_i}")) * 0.2
        obs = sm_test.apply_observation(v)
        max_iters_seen = max(max_iters_seen, int(obs["iterations"]))
    same_obs = sm_test.apply_observation(sm_test.state)
    f4_rep = {
        "max_iterations": max_iters_seen,
        "converges_le_2": max_iters_seen <= 2,
        "idempotency_gap": same_obs["idempotency_gap"],
        "repeat_drift": same_obs["drift_from_prev"],
        "tautology": sm_test.report().tautology,
    }

    # F5: Five behavioral signatures on ToyCouncilLM.
    cap_gains = {
        k: round(v["nll_before"] - v["nll_after_capped"], 6)
        for k, v in train_rep.items()
        if k.startswith("corner_")
    }
    sig1_ok = all(g > 0.0 for g in cap_gains.values())
    sig2_ok = bool(kv_preserved_all and f2_rep["scalar_address_bytes_2_layers"] == 48)
    rig_train = _rigidity_matrix(model, corners, corpus_slice=slice(0, 128))
    rig_held = _rigidity_matrix(model, corners, corpus_slice=slice(128, 256))
    sig3_ok = bool(rig_train["c0_beats_c2_on_c0"])
    sig4_ok = bool(f4_rep["converges_le_2"] and f4_rep["repeat_drift"] <= 1e-12 and f4_rep["tautology"])

    c0_ids = encode_ascii(CORNER_CORPORA[0][:128], cfg.vocab_size)
    model.apply_delta_dict(corners[0])
    nll_clean = model.nll(c0_ids)
    noise_c0 = {k: corners[0][k] + 0.15 * unit_noise[k] for k in mod_names}
    model.apply_delta_dict(noise_c0)
    nll_noisy = model.nll(c0_ids)
    sig5_ok = nll_noisy > nll_clean

    # Optional Frobenius-cap sweep: train unconstrained once, then rescale corners across caps.
    frob_sweep: list[dict[str, Any]] = []
    if sweep_frobs:
        unclamped, _ = train_three_corners_torch(model, steps=steps, lr=lr, max_corner_frob=None)
        for cap in sweep_frobs:
            scaled_c: list[dict[str, torch.Tensor]] = []
            for c_del in unclamped:
                fn = _delta_frobenius(c_del)
                factor = min(1.0, cap / max(fn, 1e-12))
                scaled_c.append({k: v * factor for k, v in c_del.items()})
            b_sw = measure_basin_and_convexity_torch(model, scaled_c)
            r_sw = _rigidity_matrix(model, scaled_c, corpus_slice=slice(0, 128))
            frob_sweep.append({
                "max_corner_frob": cap,
                "f1_pass": b_sw["f1_pass"],
                "min_stat_cos": min(v["stat_cosine"] for v in b_sw["corners"].values()),
                "max_svd_rel_err": max(v["max_svd_rel_err"] for v in b_sw["corners"].values()),
                "min_delta_cos": min(v["cosine_to_base"] for v in b_sw["corners"].values()),
                "max_path_barrier": b_sw["max_path_barrier"],
                "c0_beats_c2_on_c0": r_sw["c0_beats_c2_on_c0"],
                "all_three_diagonals_strict": r_sw["all_three_diagonals_strictly_lowest"],
                "nll_c0_on_c0": r_sw["nll_matrix"]["active_c0"]["task_c0"],
                "nll_c2_on_c0": r_sw["nll_matrix"]["active_c2"]["task_c0"],
                "simultaneous_f1_and_rigidity": b_sw["f1_pass"] and r_sw["c0_beats_c2_on_c0"],
                "simultaneous_f1_and_all_diagonals": b_sw["f1_pass"] and r_sw["all_three_diagonals_strictly_lowest"],
            })

    kappa_sweep = {
        str(kp): null_space_damp(residual, func_basis, dim_info["d2"], kappa=kp, target_d=3.0)[1]["damp_factor"]
        for kp in (0.1, 0.5, 1.0, 2.0)
    }

    base_unchanged_end = _params_sha256(model) == base_sha
    model.clear_deltas()

    report: dict[str, Any] = {
        "schema": "kgirl.fboy.torch_council.report/v1",
        "evidence_level": "L0 (CPU-only PyTorch ToyCouncilLM, full attention/MLP backprop, ChaosRNG, GPU untouched)",
        "torch_version": torch.__version__,
        "device": "cpu",
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "config": cfg.to_dict(),
        "train_hyperparams": {"steps": steps, "lr": lr, "max_corner_frob": max_corner_frob},
        "base_weights_unchanged_end_to_end": base_unchanged_end,
        "f1_training": train_rep,
        "f1_basin_and_convexity": basin_rep,
        "f2_addressing": f2_rep,
        "f3_fpc": f3_rep,
        "f4_self_model": f4_rep,
        "f5_behavioral_signatures": {
            "signatures": {
                "capability_vs_entropy": {"pass": sig1_ok, "nll_gains": cap_gains},
                "rapid_mode_switching": {"pass": sig2_ok, "kv_preserved": kv_preserved_all, "scalar_bytes": 48},
                "address_rigidity": {
                    "pass": sig3_ok,
                    "train_slice": rig_train,
                    "heldout_slice": rig_held,
                },
                "persistent_self_model": {"pass": sig4_ok, "max_iters": max_iters_seen, "repeat_drift": same_obs["drift_from_prev"]},
                "no_free_novelty_from_noise": {"pass": sig5_ok, "nll_clean": round(nll_clean, 6), "nll_noisy": round(nll_noisy, 6)},
            },
            "kappa_sensitivity_damp_factor": kappa_sweep,
            "f6_nested_multiscale": {"status": "DEFERRED"},
        },
        "frob_cap_sweep": frob_sweep,
    }
    encoded = json.dumps(report, indent=2, sort_keys=True)
    report["report_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_toy_council_fboy_suite()
    print(json.dumps(rep, indent=2, sort_keys=True))
