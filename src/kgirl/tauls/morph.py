"""Dynamic capacity scaling (grow, shrink, and spectral rank denoising) for TA-ULS models.

All morphing operations preserve the `TAULSConfig` contract so morphed models save and reload cleanly with
standard `TAULS` checkpoints:

    grow_width     widen SwiGLU MLPs (adds chaos-initialized gate/up rows + zeroed down cols -> exact identity)
    shrink_width   prune lowest-saliency SwiGLU hidden units to the next narrower valid width
    grow_depth     append zero-residual Block(s) so output at step 0 is identical
    shrink_depth   drop lowest-energy non-first Block(s)
    shrink_ranks   denoise low-rank weight matrices via truncated SVD while keeping >= energy_keep Frobenius norm
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from . import chaos
from .model import TAULS, TAULSConfig, _round
from .weight_bank import analyze_weight_distribution, dequantize_model, factor_low_rank_svd


@dataclass(frozen=True)
class MorphPolicy:
    grow_saturation_threshold: float = 0.42
    shrink_redundancy_threshold: float = 0.20
    min_layers: int = 2
    max_layers: int = 12
    min_control_mult: float = 1.0
    max_control_mult: float = 4.0
    min_mlp_mult: float = 1.5
    max_mlp_mult: float = 6.0
    max_params: int = 80_000_000
    target_params: int = 0
    shrink_rank_energy: float = 0.985
    seed: float = 0.4123

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _block_energy(block) -> float:
    e = float(torch.linalg.norm(block.attn.out.weight.detach().float()).item())
    if block.control.two_level:
        e += float(torch.linalg.norm(block.control.meta.down.weight.detach().float()).item())
        e += float(torch.linalg.norm(block.control.auto.down.weight.detach().float()).item())
    else:
        e += float(torch.linalg.norm(block.control.mlp.down.weight.detach().float()).item())
    return e


def _next_mult(d: int, cur_mult: float, direction: int, two_level: bool,
               min_mult: float, max_mult: float) -> float | None:
    """Find the next valid multiplier changing SwiGLU hidden width by +-64."""
    cur_h = _round(cur_mult * d)
    step = 1 if direction > 0 else -1
    for k in range(1, 32):
        target_h = cur_h + step * 64 * k
        if target_h < 64:
            return None
        cand = (target_h - 1e-6) / d
        if direction > 0 and cand > max_mult + 1e-6:
            return None
        if direction < 0 and cand < min_mult - 1e-6:
            return None
        actual_h = _round(cand * d)
        if actual_h != target_h:
            cand = target_h / d
            actual_h = _round(cand * d)
        if (direction > 0 and actual_h > cur_h) or (direction < 0 and actual_h < cur_h):
            if two_level and _round(actual_h / 2) < 64:
                continue
            return float(cand)
    return None


def diagnose_capacity(model: TAULS, policy: MorphPolicy = MorphPolicy(), *,
                      plateaued: bool = False) -> dict[str, Any]:
    """Inspect weight-matrix spectral profiles across `model.blocks` and recommend a morph action."""
    dense = dequantize_model(model) if any(
        type(m).__name__ == "MatrixLinear" for m in model.modules()
    ) else model
    cfg = dense.cfg
    num_params = dense.num_params()

    rank_ratios: list[float] = []
    entropies: list[float] = []
    stabilities: list[float] = []
    low_rank_layers = 0
    total_2d = 0

    for name, param in dense.named_parameters():
        if not name.startswith("blocks.") or param.ndim != 2:
            continue
        prof = analyze_weight_distribution(param.detach().float().cpu().numpy(),
                                           energy_target=policy.shrink_rank_energy)
        total_2d += 1
        rank_ratios.append(prof.effective_rank_ratio)
        entropies.append(prof.weight_entropy)
        stabilities.append(prof.overall_stability)
        if prof.low_rank_savings <= 0.55:
            low_rank_layers += 1

    residual_energies = [_block_energy(b) for b in dense.blocks]
    mean_rank_ratio = float(np.mean(rank_ratios)) if rank_ratios else 0.0
    mean_entropy = float(np.mean(entropies)) if entropies else 0.0
    mean_stability = float(np.mean(stabilities)) if stabilities else 1.0

    can_grow_w = _next_mult(
        cfg.d_model,
        cfg.control_mult if cfg.two_level else cfg.mlp_mult,
        +1,
        cfg.two_level,
        policy.min_control_mult if cfg.two_level else policy.min_mlp_mult,
        policy.max_control_mult if cfg.two_level else policy.max_mlp_mult,
    ) is not None
    can_shrink_w = _next_mult(
        cfg.d_model,
        cfg.control_mult if cfg.two_level else cfg.mlp_mult,
        -1,
        cfg.two_level,
        policy.min_control_mult if cfg.two_level else policy.min_mlp_mult,
        policy.max_control_mult if cfg.two_level else policy.max_mlp_mult,
    ) is not None
    can_grow_d = cfg.n_layers < policy.max_layers
    can_shrink_d = cfg.n_layers > policy.min_layers

    action = "hold"
    reason = "capacity matches observed weight rank distribution"
    if policy.target_params > 0 and num_params > policy.target_params:
        if can_shrink_w:
            action = "shrink_width"
            reason = f"params {num_params:,} exceed target {policy.target_params:,}"
        elif can_shrink_d:
            action = "shrink_depth"
            reason = f"params {num_params:,} exceed target {policy.target_params:,} at minimum width"
    elif total_2d > 0 and mean_rank_ratio < policy.shrink_redundancy_threshold:
        if low_rank_layers >= max(1, total_2d // 3):
            action = "shrink_ranks"
            reason = (f"low effective rank ratio ({mean_rank_ratio:.3f} < {policy.shrink_redundancy_threshold:.3f}) "
                      f"with {low_rank_layers}/{total_2d} low-rank layers")
        elif can_shrink_w:
            action = "shrink_width"
            reason = f"mean effective rank ratio {mean_rank_ratio:.3f} indicates over-wide MLPs"
        elif can_shrink_d:
            action = "shrink_depth"
            reason = f"mean effective rank ratio {mean_rank_ratio:.3f} indicates redundant blocks"
    elif (plateaued or (total_2d > 0 and mean_rank_ratio >= policy.grow_saturation_threshold)) and num_params < policy.max_params:
        if can_grow_w:
            action = "grow_width"
            reason = ("validation plateaued" if plateaued
                      else f"saturated effective rank ratio ({mean_rank_ratio:.3f} >= {policy.grow_saturation_threshold:.3f})")
        elif can_grow_d:
            action = "grow_depth"
            reason = "width at ceiling; adding residual block capacity"

    return {
        "action": action,
        "reason": reason,
        "num_params": int(num_params),
        "n_layers": int(cfg.n_layers),
        "d_model": int(cfg.d_model),
        "mean_rank_ratio": mean_rank_ratio,
        "mean_weight_entropy": mean_entropy,
        "mean_stability": mean_stability,
        "low_rank_layers": low_rank_layers,
        "total_2d_layers": total_2d,
        "residual_energies": residual_energies,
        "plateaued": bool(plateaued),
    }


def _copy_matching_params(src: TAULS, dst: TAULS) -> None:
    s_sd = src.state_dict()
    d_sd = dst.state_dict()
    with torch.no_grad():
        for k, v in d_sd.items():
            if k in s_sd and s_sd[k].shape == v.shape:
                v.copy_(s_sd[k].to(device=v.device, dtype=v.dtype))


def _swiglu_grow(old_mod, new_mod, seed: float, stream_tag: str, std: float) -> None:
    old_h = old_mod.down.weight.shape[1]
    new_h = new_mod.down.weight.shape[1]
    dev = new_mod.down.weight.device
    dt = new_mod.down.weight.dtype
    with torch.no_grad():
        og = old_mod.gate_up.weight.to(device=dev, dtype=dt)
        ng = new_mod.gate_up.weight
        ng[:old_h].copy_(og[:old_h])
        ng[new_h:new_h + old_h].copy_(og[old_h:2 * old_h])
        if new_h > old_h:
            extra = (new_h - old_h) * ng.shape[1]
            z_g = chaos.normal(extra, seed, chaos.stream_id("morph", stream_tag, "gate"))
            z_u = chaos.normal(extra, seed, chaos.stream_id("morph", stream_tag, "up"))
            ng[old_h:new_h].copy_(torch.from_numpy(z_g).view(new_h - old_h, ng.shape[1]).to(device=dev, dtype=dt) * std)
            ng[new_h + old_h:2 * new_h].copy_(
                torch.from_numpy(z_u).view(new_h - old_h, ng.shape[1]).to(device=dev, dtype=dt) * std
            )
        new_mod.down.weight[:, :old_h].copy_(old_mod.down.weight.to(device=dev, dtype=dt))
        if new_h > old_h:
            new_mod.down.weight[:, old_h:new_h].zero_()


def _swiglu_shrink(old_mod, new_mod) -> None:
    old_h = old_mod.down.weight.shape[1]
    new_h = new_mod.down.weight.shape[1]
    dev = new_mod.down.weight.device
    dt = new_mod.down.weight.dtype
    with torch.no_grad():
        if new_h >= old_h:
            new_mod.gate_up.weight.copy_(old_mod.gate_up.weight.to(device=dev, dtype=dt))
            new_mod.down.weight.copy_(old_mod.down.weight.to(device=dev, dtype=dt))
            return
        og = old_mod.gate_up.weight.detach().float()
        od = old_mod.down.weight.detach().float()
        g_norm = og[:old_h].norm(dim=1)
        u_norm = og[old_h:2 * old_h].norm(dim=1)
        d_norm = od.norm(dim=0)
        saliency = (g_norm * u_norm * d_norm).cpu().numpy()
        keep = np.sort(np.argpartition(-saliency, new_h - 1)[:new_h])
        idx = torch.from_numpy(keep).to(device=og.device, dtype=torch.long)
        ng = new_mod.gate_up.weight
        ng[:new_h].copy_(og[idx].to(device=dev, dtype=dt))
        ng[new_h:2 * new_h].copy_(og[old_h + idx].to(device=dev, dtype=dt))
        new_mod.down.weight.copy_(od[:, idx].to(device=dev, dtype=dt))


def grow_width(model: TAULS, *, policy: MorphPolicy = MorphPolicy(),
               seed: float | None = None) -> tuple[TAULS, dict[str, Any]]:
    """Expand SwiGLU MLP hidden dimensions to the next valid width step (function-preserving at step 0)."""
    src = dequantize_model(model) if any(type(m).__name__ == "MatrixLinear" for m in model.modules()) else model
    cfg = src.cfg
    use_seed = policy.seed if seed is None else seed
    cur_mult = cfg.control_mult if cfg.two_level else cfg.mlp_mult
    new_mult = _next_mult(
        cfg.d_model, cur_mult, +1, cfg.two_level,
        policy.min_control_mult if cfg.two_level else policy.min_mlp_mult,
        policy.max_control_mult if cfg.two_level else policy.max_mlp_mult,
    )
    if new_mult is None:
        return src, {"action": "grow_width", "changed": False, "reason": "width already at policy max",
                     "params_before": src.num_params(), "params_after": src.num_params()}

    d = cfg.to_dict()
    if cfg.two_level:
        d["control_mult"] = new_mult
    else:
        d["mlp_mult"] = new_mult
    new_cfg = TAULSConfig.from_dict(d)
    device = src.embed.weight.device
    dtype = src.embed.weight.dtype
    dst = TAULS(new_cfg).to(device=device, dtype=dtype)
    if dst.num_params() > policy.max_params:
        return src, {"action": "grow_width", "changed": False,
                     "reason": f"grown params {dst.num_params():,} would exceed max_params {policy.max_params:,}",
                     "params_before": src.num_params(), "params_after": src.num_params()}

    _copy_matching_params(src, dst)
    for i, (sb, db) in enumerate(zip(src.blocks, dst.blocks)):
        if cfg.two_level:
            _swiglu_grow(sb.control.meta, db.control.meta, use_seed, f"b{i}.meta", cfg.init_std)
            _swiglu_grow(sb.control.auto, db.control.auto, use_seed, f"b{i}.auto", cfg.init_std)
        else:
            _swiglu_grow(sb.control.mlp, db.control.mlp, use_seed, f"b{i}.mlp", cfg.init_std)

    return dst, {
        "action": "grow_width",
        "changed": True,
        "params_before": src.num_params(),
        "params_after": dst.num_params(),
        "old_cfg": cfg.to_dict(),
        "new_cfg": new_cfg.to_dict(),
    }


def shrink_width(model: TAULS, *, policy: MorphPolicy = MorphPolicy()) -> tuple[TAULS, dict[str, Any]]:
    """Narrow SwiGLU MLP hidden dimensions by keeping highest-saliency hidden units."""
    src = dequantize_model(model) if any(type(m).__name__ == "MatrixLinear" for m in model.modules()) else model
    cfg = src.cfg
    cur_mult = cfg.control_mult if cfg.two_level else cfg.mlp_mult
    new_mult = _next_mult(
        cfg.d_model, cur_mult, -1, cfg.two_level,
        policy.min_control_mult if cfg.two_level else policy.min_mlp_mult,
        policy.max_control_mult if cfg.two_level else policy.max_mlp_mult,
    )
    if new_mult is None:
        return src, {"action": "shrink_width", "changed": False, "reason": "width already at policy min",
                     "params_before": src.num_params(), "params_after": src.num_params()}

    d = cfg.to_dict()
    if cfg.two_level:
        d["control_mult"] = new_mult
    else:
        d["mlp_mult"] = new_mult
    new_cfg = TAULSConfig.from_dict(d)
    device = src.embed.weight.device
    dtype = src.embed.weight.dtype
    dst = TAULS(new_cfg).to(device=device, dtype=dtype)
    _copy_matching_params(src, dst)
    for sb, db in zip(src.blocks, dst.blocks):
        if cfg.two_level:
            _swiglu_shrink(sb.control.meta, db.control.meta)
            _swiglu_shrink(sb.control.auto, db.control.auto)
        else:
            _swiglu_shrink(sb.control.mlp, db.control.mlp)

    return dst, {
        "action": "shrink_width",
        "changed": True,
        "params_before": src.num_params(),
        "params_after": dst.num_params(),
        "old_cfg": cfg.to_dict(),
        "new_cfg": new_cfg.to_dict(),
    }


def _zero_block_residual_(block) -> None:
    with torch.no_grad():
        block.attn.out.weight.zero_()
        if block.control.two_level:
            block.control.meta.down.weight.zero_()
            block.control.auto.down.weight.zero_()
            block.control.mix.zero_()
            if block.control.recur is not None:
                block.control.recur.weight.zero_()
        else:
            block.control.mlp.down.weight.zero_()
        if block.kfp is not None:
            block.kfp.weight.zero_()
        if block.regulator is not None:
            block.regulator.ctrl.weight.zero_()
            block.regulator.ctrl.bias.zero_()


def _copy_block(src_block, dst_block) -> None:
    s_sd = src_block.state_dict()
    d_sd = dst_block.state_dict()
    with torch.no_grad():
        for k, v in d_sd.items():
            if k in s_sd and s_sd[k].shape == v.shape:
                v.copy_(s_sd[k].to(device=v.device, dtype=v.dtype))


def grow_depth(model: TAULS, add_layers: int = 1, *,
               policy: MorphPolicy = MorphPolicy()) -> tuple[TAULS, dict[str, Any]]:
    """Insert `add_layers` zero-residual blocks (function-preserving at step 0)."""
    src = dequantize_model(model) if any(type(m).__name__ == "MatrixLinear" for m in model.modules()) else model
    cfg = src.cfg
    add = max(1, int(add_layers))
    if cfg.n_layers + add > policy.max_layers:
        return src, {"action": "grow_depth", "changed": False,
                     "reason": f"n_layers {cfg.n_layers} + {add} exceeds max_layers {policy.max_layers}",
                     "params_before": src.num_params(), "params_after": src.num_params()}

    d = cfg.to_dict()
    d["n_layers"] = cfg.n_layers + add
    new_cfg = TAULSConfig.from_dict(d)
    device = src.embed.weight.device
    dtype = src.embed.weight.dtype
    dst = TAULS(new_cfg).to(device=device, dtype=dtype)
    if dst.num_params() > policy.max_params:
        return src, {"action": "grow_depth", "changed": False,
                     "reason": f"grown params {dst.num_params():,} would exceed max_params {policy.max_params:,}",
                     "params_before": src.num_params(), "params_after": src.num_params()}

    _copy_matching_params(src, dst)
    if cfg.h_cycles:
        old_l = cfg.l_layers
        for i in range(old_l):
            _copy_block(src.blocks[i], dst.blocks[i])
        for i in range(old_l, old_l + add):
            _zero_block_residual_(dst.blocks[i])
        for j in range(cfg.h_layers):
            _copy_block(src.blocks[old_l + j], dst.blocks[old_l + add + j])
    else:
        for i in range(cfg.n_layers):
            _copy_block(src.blocks[i], dst.blocks[i])
        for i in range(cfg.n_layers, new_cfg.n_layers):
            _zero_block_residual_(dst.blocks[i])

    return dst, {
        "action": "grow_depth",
        "changed": True,
        "added_layers": add,
        "params_before": src.num_params(),
        "params_after": dst.num_params(),
        "old_cfg": cfg.to_dict(),
        "new_cfg": new_cfg.to_dict(),
    }


def shrink_depth(model: TAULS, drop_layers: int = 1, *,
                 policy: MorphPolicy = MorphPolicy()) -> tuple[TAULS, dict[str, Any]]:
    """Drop `drop_layers` lowest-residual-energy non-first blocks."""
    src = dequantize_model(model) if any(type(m).__name__ == "MatrixLinear" for m in model.modules()) else model
    cfg = src.cfg
    drop = max(1, int(drop_layers))
    if cfg.n_layers - drop < policy.min_layers:
        return src, {"action": "shrink_depth", "changed": False,
                     "reason": f"cannot drop below min_layers {policy.min_layers}",
                     "params_before": src.num_params(), "params_after": src.num_params()}

    if cfg.h_cycles:
        eligible = [i for i in range(1, cfg.l_layers)]
        if len(eligible) < drop:
            return src, {"action": "shrink_depth", "changed": False,
                         "reason": "insufficient non-first L-stack layers to drop",
                         "params_before": src.num_params(), "params_after": src.num_params()}
    else:
        eligible = [i for i in range(1, cfg.n_layers)]
        if len(eligible) < drop:
            return src, {"action": "shrink_depth", "changed": False,
                         "reason": "insufficient non-first layers to drop",
                         "params_before": src.num_params(), "params_after": src.num_params()}

    scored = sorted(eligible, key=lambda i: (_block_energy(src.blocks[i]), -i))
    dropped = set(scored[:drop])
    kept = [i for i in range(cfg.n_layers) if i not in dropped]

    d = cfg.to_dict()
    d["n_layers"] = len(kept)
    new_cfg = TAULSConfig.from_dict(d)
    dst = TAULS(new_cfg).to(device=src.embed.weight.device, dtype=src.embed.weight.dtype)
    _copy_matching_params(src, dst)
    for dst_i, src_i in enumerate(kept):
        _copy_block(src.blocks[src_i], dst.blocks[dst_i])

    return dst, {
        "action": "shrink_depth",
        "changed": True,
        "dropped_indices": sorted(dropped),
        "params_before": src.num_params(),
        "params_after": dst.num_params(),
        "old_cfg": cfg.to_dict(),
        "new_cfg": new_cfg.to_dict(),
    }


def shrink_ranks(model: TAULS, *, energy_keep: float = 0.985,
                 min_elems: int = 2048) -> tuple[TAULS, dict[str, Any]]:
    """Spectrally denoise eligible block 2-D weights to low-rank projections capturing `energy_keep` energy."""
    dst = dequantize_model(model) if any(
        type(m).__name__ == "MatrixLinear" for m in model.modules()
    ) else copy.deepcopy(model)
    denoised = 0
    ranks_kept: list[int] = []
    rel_errors: list[float] = []

    with torch.no_grad():
        for name, param in dst.named_parameters():
            if not name.startswith("blocks.") or param.ndim != 2 or param.numel() < min_elems:
                continue
            w_np = param.detach().float().cpu().numpy()
            m, n = w_np.shape
            a, b, r = factor_low_rank_svd(w_np, energy_keep)
            if r >= int(0.75 * min(m, n)):
                continue
            w_rec = a @ b
            denom = max(float(np.linalg.norm(w_np)), 1e-12)
            rel_err = float(np.linalg.norm(w_np - w_rec) / denom)
            param.copy_(torch.from_numpy(w_rec).to(device=param.device, dtype=param.dtype))
            denoised += 1
            ranks_kept.append(r)
            rel_errors.append(rel_err)

    return dst, {
        "action": "shrink_ranks",
        "changed": denoised > 0,
        "denoised_layers": denoised,
        "mean_rank_kept": float(np.mean(ranks_kept)) if ranks_kept else 0.0,
        "mean_rel_error": float(np.mean(rel_errors)) if rel_errors else 0.0,
        "params_before": dst.num_params(),
        "params_after": dst.num_params(),
    }
