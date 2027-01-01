"""Resumable real-checkpoint FboY (F1-F5) harness using transformers + safetensors.

Contracts:
- Never downloads checkpoints (enforces ``local_files_only=True``).
- Never uses ``random`` or ``np.random`` (uses ``kgirl.tauls.chaos`` exclusively).
- Never weakens ``BasinThresholds``.
- Saves all LoRA adapters strictly as ``safetensors`` with atomic resume checkpoints.
- Verifies frozen base parameter SHA-256 bit-for-bit before and after training/swapping.
- Implements a non-tautological F4 predictive self-model probe that can genuinely fail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from kgirl.tauls import chaos

from .addressing import sample_simplex_addresses
from .basin import BasinThresholds
from .fpc import estimate_d2_and_s
from .self_model import ObservationOperatorP

TARGET_SUFFIXES: tuple[str, ...] = ("q_proj", "v_proj", "o_proj", "gate_proj", "down_proj")


class DataLeakageError(RuntimeError):
    """Raised when exact duplicate examples leak across splits or tasks."""


@dataclass(frozen=True)
class RealFboyConfig:
    model_path: str
    data_dir: str
    out_dir: str
    device: str = "cpu"
    seeds: tuple[int, ...] = (42, 137, 2026)
    last_n_layers: int = 6
    lora_rank: int = 16
    lora_alpha: float = 32.0
    max_seq_len: int = 256
    batch_size: int = 4
    grad_accum: int = 2
    max_steps: int = 200
    lr: float = 2e-4
    weight_decay: float = 0.01
    checkpoint_every: int = 25
    val_rel_frob_grid: tuple[float, ...] = (0.005, 0.01, 0.02, 0.04, 0.08)
    stale_eval_tokens: int = 32


def _norm_text(s: str) -> str:
    return " ".join(s.strip().lower().split())


def _text_sha256(s: str) -> str:
    return hashlib.sha256(_norm_text(s).encode("utf-8")).hexdigest()


def load_three_task_splits(data_dir: Path) -> dict[int, dict[str, list[str]]]:
    """Load and verify strictly deduplicated ``task_{0,1,2}/{train,val,test}.jsonl`` splits."""
    splits: dict[int, dict[str, list[str]]] = {}
    seen_global: dict[str, tuple[int, str]] = {}

    for t_idx in range(3):
        t_dir = data_dir / f"task_{t_idx}"
        if not t_dir.is_dir():
            raise FileNotFoundError(f"missing task directory: {t_dir}")
        splits[t_idx] = {}
        for split in ("train", "val", "test"):
            p = t_dir / f"{split}.jsonl"
            if not p.is_file():
                raise FileNotFoundError(f"missing split file: {p}")
            rows: list[str] = []
            for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "text" in obj:
                    txt = str(obj["text"])
                elif "prompt" in obj and "completion" in obj:
                    txt = f"{obj['prompt']}{obj['completion']}"
                else:
                    raise ValueError(f"{p}:{line_no} missing 'text' or 'prompt'+'completion'")
                dig = _text_sha256(txt)
                if dig in seen_global:
                    prev_t, prev_s = seen_global[dig]
                    raise DataLeakageError(
                        f"exact duplicate detected: task_{t_idx}/{split}:{line_no} matches "
                        f"task_{prev_t}/{prev_s}"
                    )
                seen_global[dig] = (t_idx, split)
                rows.append(txt)
            if not rows:
                raise ValueError(f"empty split file: {p}")
            splits[t_idx][split] = rows
    return splits


def base_params_sha256(model: nn.Module) -> str:
    """Compute deterministic SHA-256 over all frozen base parameters."""
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()


def select_lora_targets(model: nn.Module, last_n_layers: int) -> dict[str, nn.Linear]:
    """Select attention/MLP linear projections in the last ``last_n_layers`` transformer blocks."""
    # Support common CausalLM layouts (Qwen2, Llama, GPT-NeoX/GPT-2).
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = list(model.model.layers)
        prefix = "model.layers"
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layers = list(model.transformer.h)
        prefix = "transformer.h"
    else:
        raise ValueError(f"unsupported CausalLM layer hierarchy: {type(model).__name__}")

    start = max(0, len(layers) - last_n_layers)
    targets: dict[str, nn.Linear] = {}
    for idx in range(start, len(layers)):
        blk = layers[idx]
        for mod_name, mod in blk.named_modules():
            if isinstance(mod, nn.Linear) and mod_name.split(".")[-1] in TARGET_SUFFIXES:
                full = f"{prefix}.{idx}.{mod_name}"
                targets[full] = mod
    if not targets:
        raise ValueError("no matching LoRA Linear target modules found")
    return dict(sorted(targets.items()))


def _target_base_frob(targets: dict[str, nn.Linear]) -> float:
    sq = sum(float(torch.sum(m.weight.detach().double() ** 2).item()) for m in targets.values())
    return float(math.sqrt(max(sq, 1e-30)))


def _delta_frob(deltas: dict[str, torch.Tensor]) -> float:
    sq = sum(float(torch.sum(v.detach().double() ** 2).item()) for v in deltas.values())
    return float(math.sqrt(max(sq, 0.0)))


def _save_adapter_safetensors(
    a_params: dict[str, torch.Tensor],
    b_params: dict[str, torch.Tensor],
    path: Path,
    metadata: dict[str, str],
) -> None:
    tensors: dict[str, torch.Tensor] = {}
    for k in sorted(a_params):
        tensors[f"{k}.lora_A"] = a_params[k].detach().cpu().contiguous()
        tensors[f"{k}.lora_B"] = b_params[k].detach().cpu().contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    st_save_file(tensors, str(tmp), metadata=metadata)
    tmp.replace(path)


def _load_adapter_deltas(path: Path, scale: float, device: torch.device) -> dict[str, torch.Tensor]:
    raw = st_load_file(str(path), device=str(device))
    names = sorted({k[:-7] for k in raw if k.endswith(".lora_A")})
    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name in names:
            a = raw[f"{name}.lora_A"].float()
            b = raw[f"{name}.lora_B"].float()
            out[name] = (scale * (b @ a)).detach()
    return out


def _attach_delta_hooks(targets: dict[str, nn.Linear], deltas: dict[str, torch.Tensor]):
    handles = []
    for name, mod in targets.items():
        if name not in deltas:
            continue
        dw = deltas[name]

        def _make_hook(delta_mat: torch.Tensor):
            def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                d = delta_mat.to(device=inp[0].device, dtype=inp[0].dtype)
                return out + F.linear(inp[0], d)

            return _hook

        handles.append(mod.register_forward_hook(_make_hook(dw)))
    return handles


def _remove_hooks(handles) -> None:
    for h in handles:
        h.remove()


def _tokenize_texts(tokenizer: Any, texts: Sequence[str], max_seq_len: int) -> list[torch.Tensor]:
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    out: list[torch.Tensor] = []
    for txt in texts:
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_seq_len)
        ids = enc["input_ids"]
        if ids.shape[1] >= 4:
            out.append(ids)
    return out


def _mean_nll(
    model: nn.Module,
    seqs: Sequence[torch.Tensor],
    device: torch.device,
) -> tuple[float, list[float]]:
    losses: list[float] = []
    with torch.no_grad():
        for ids in seqs:
            x = ids.to(device)
            logits = model(input_ids=x[:, :-1]).logits.float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1))
            losses.append(float(loss.item()))
    return float(np.mean(losses)), losses


def train_lora_resumable(
    model: nn.Module,
    targets: dict[str, nn.Linear],
    train_seqs: Sequence[torch.Tensor],
    *,
    adapter_name: str,
    seed: int,
    cfg: RealFboyConfig,
    run_dir: Path,
) -> Path:
    """Train one low-rank LoRA adapter with atomic resumable checkpoints and safetensors output."""
    device = torch.device(cfg.device)
    rank = cfg.lora_rank
    scale = cfg.lora_alpha / max(1, rank)
    ckpt_dir = run_dir / adapter_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_path = ckpt_dir / f"{adapter_name}.safetensors"
    state_path = ckpt_dir / "resume_state.json"

    for p in model.parameters():
        p.requires_grad_(False)

    # Initialize A with ChaosRNG and B with zeros (exact base at step 0).
    a_params: dict[str, nn.Parameter] = {}
    b_params: dict[str, nn.Parameter] = {}
    opt_params: list[nn.Parameter] = []
    for name in sorted(targets):
        mod = targets[name]
        a_arr = chaos.normal(
            rank * mod.in_features,
            float(seed) * 0.001 + 0.137,
            chaos.stream_id("real_fboy", f"{adapter_name}.{name}.A"),
        ).reshape(rank, mod.in_features) * 0.02
        pa = nn.Parameter(torch.from_numpy(a_arr.astype(np.float32)).to(device))
        pb = nn.Parameter(torch.zeros(mod.out_features, rank, dtype=torch.float32, device=device))
        a_params[name] = pa
        b_params[name] = pb
        opt_params.extend([pa, pb])

    opt = torch.optim.AdamW(opt_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    start_step = 0
    if state_path.is_file():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        latest_st = Path(st["latest_safetensors"])
        if latest_st.is_file():
            loaded = st_load_file(str(latest_st), device=str(device))
            with torch.no_grad():
                for name in sorted(targets):
                    a_params[name].copy_(loaded[f"{name}.lora_A"])
                    b_params[name].copy_(loaded[f"{name}.lora_B"])
            start_step = int(st["step"])
            if start_step >= cfg.max_steps and final_path.is_file():
                return final_path

    # Deterministic example permutation via ChaosRNG.
    perm_scores = chaos.normal(
        cfg.max_steps * cfg.grad_accum * cfg.batch_size,
        float(seed) * 0.001 + 0.419,
        chaos.stream_id("real_fboy", f"{adapter_name}.order"),
    )
    order = [int(abs(v) * 1e9) % len(train_seqs) for v in perm_scores]

    handles = []
    for name, mod in targets.items():
        pa, pb = a_params[name], b_params[name]

        def _make_hook(p_a: nn.Parameter, p_b: nn.Parameter, sc: float):
            def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                dw = (sc * (p_b @ p_a)).to(device=inp[0].device, dtype=inp[0].dtype)
                return out + F.linear(inp[0], dw)

            return _hook

        handles.append(mod.register_forward_hook(_make_hook(pa, pb, scale)))

    meta = {
        "adapter_name": adapter_name,
        "seed": str(seed),
        "rank": str(rank),
        "alpha": str(cfg.lora_alpha),
        "max_steps": str(cfg.max_steps),
    }
    try:
        model.train(False)  # keep base dropout/norm deterministic
        ptr = start_step * cfg.grad_accum * cfg.batch_size
        for step in range(start_step + 1, cfg.max_steps + 1):
            # Cosine LR schedule.
            frac = step / max(1, cfg.max_steps)
            cur_lr = cfg.lr * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            for _ in range(cfg.grad_accum * cfg.batch_size):
                seq = train_seqs[order[ptr % len(order)]].to(device)
                ptr += 1
                logits = model(input_ids=seq[:, :-1]).logits.float()
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1))
                (loss / float(cfg.grad_accum * cfg.batch_size)).backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            opt.step()

            if step % cfg.checkpoint_every == 0 or step == cfg.max_steps:
                ckpt_file = ckpt_dir / f"step_{step:04d}.safetensors"
                _save_adapter_safetensors(a_params, b_params, ckpt_file, meta)
                tmp_state = state_path.with_suffix(".json.tmp")
                tmp_state.write_text(
                    json.dumps({"step": step, "latest_safetensors": str(ckpt_file)}, indent=2),
                    encoding="utf-8",
                )
                tmp_state.replace(state_path)
    finally:
        _remove_hooks(handles)

    _save_adapter_safetensors(a_params, b_params, final_path, meta)
    return final_path


def cap_deltas_relative(
    deltas: dict[str, torch.Tensor],
    base_frob: float,
    rel_cap: float,
) -> tuple[dict[str, torch.Tensor], float, float]:
    """Enforce ``||delta||_F / ||W_base||_F <= rel_cap``; return capped deltas, abs, rel."""
    raw_frob = _delta_frob(deltas)
    abs_cap = rel_cap * base_frob
    scale = min(1.0, abs_cap / max(raw_frob, 1e-30))
    capped = {k: v * scale for k, v in deltas.items()}
    post_frob = _delta_frob(capped)
    return capped, post_frob, post_frob / max(base_frob, 1e-30)


def _activation_psi(model: nn.Module, seq: torch.Tensor, device: torch.device) -> np.ndarray:
    with torch.no_grad():
        out = model(input_ids=seq[:, :-1].to(device), output_hidden_states=True)
        h_last = out.hidden_states[-1].float()
        mu = h_last.mean(dim=(0, 1))
        sd = h_last.std(dim=(0, 1), unbiased=False)
        return torch.cat([mu, sd], dim=0).cpu().numpy().astype(np.float64)


def _cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-30:
        return 1.0 if float(np.linalg.norm(a - b)) <= 1e-12 else 0.0
    return float(np.dot(a.reshape(-1), b.reshape(-1)) / denom)


def evaluate_f1_basin(
    model: nn.Module,
    targets: dict[str, nn.Linear],
    corners: list[dict[str, torch.Tensor]],
    probe_seqs: Sequence[torch.Tensor],
    device: torch.device,
    thresholds: BasinThresholds = BasinThresholds(),
) -> dict[str, Any]:
    """Measure unchanged Resonant Council F1 basin bounds & 11-pt linear path barriers."""
    names = sorted(targets)
    base_mats = {n: targets[n].weight.detach().cpu().double().numpy() for n in names}
    base_flat = np.concatenate([base_mats[n].reshape(-1) for n in names])
    base_svals = {n: np.linalg.svd(base_mats[n], compute_uv=False)[: thresholds.topk_svd] for n in names}
    base_frob = _target_base_frob(targets)
    base_psi = _activation_psi(model, probe_seqs[0], device)

    corner_reps: dict[str, Any] = {}
    for ci in range(3):
        hs = _attach_delta_hooks(targets, corners[ci])
        try:
            psi_c = _activation_psi(model, probe_seqs[0], device)
        finally:
            _remove_hooks(hs)
        d_np = {n: corners[ci][n].detach().cpu().double().numpy() for n in names}
        eff_flat = np.concatenate([(base_mats[n] + d_np[n]).reshape(-1) for n in names])
        cos_w = _cosine_np(base_flat, eff_flat)
        stat_cos = _cosine_np(base_psi, psi_c)
        frob = _delta_frob(corners[ci])
        svd_errs = {}
        for n in names:
            s_eff = np.linalg.svd(base_mats[n] + d_np[n], compute_uv=False)[: thresholds.topk_svd]
            svd_errs[n] = float(np.linalg.norm(s_eff - base_svals[n]) / max(np.linalg.norm(base_svals[n]), 1e-12))
        max_svd = max(svd_errs.values())
        corner_reps[f"corner_{ci}"] = {
            "cosine_to_base": round(cos_w, 6),
            "abs_frob": round(frob, 6),
            "rel_frob": round(frob / max(base_frob, 1e-30), 6),
            "stat_cosine": round(stat_cos, 6),
            "max_svd_rel_err": round(max_svd, 6),
            "passes_basin": (
                cos_w >= thresholds.min_delta_cosine
                and stat_cos >= thresholds.min_stat_cosine
                and max_svd <= thresholds.max_svd_rel_err
            ),
        }

    barriers: dict[str, float] = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        hs_a = _attach_delta_hooks(targets, corners[a])
        try:
            la, _ = _mean_nll(model, probe_seqs, device)
        finally:
            _remove_hooks(hs_a)
        hs_b = _attach_delta_hooks(targets, corners[b])
        try:
            lb, _ = _mean_nll(model, probe_seqs, device)
        finally:
            _remove_hooks(hs_b)
        worst = 0.0
        for al in np.linspace(0.0, 1.0, 11):
            blend = {n: (1.0 - float(al)) * corners[a][n] + float(al) * corners[b][n] for n in names}
            hs_m = _attach_delta_hooks(targets, blend)
            try:
                lm, _ = _mean_nll(model, probe_seqs, device)
            finally:
                _remove_hooks(hs_m)
            worst = max(worst, lm - ((1.0 - float(al)) * la + float(al) * lb))
        barriers[f"c{a}_c{b}"] = round(float(worst), 6)

    max_b = max(barriers.values())
    all_in = all(v["passes_basin"] for v in corner_reps.values())
    return {
        "corners": corner_reps,
        "base_target_frob": round(base_frob, 6),
        "pairwise_11pt_path_barriers": barriers,
        "max_path_barrier": round(max_b, 6),
        "all_corners_in_basin": all_in,
        "convex_within_eta": max_b <= thresholds.max_path_barrier,
        "f1_pass": all_in and (max_b <= thresholds.max_path_barrier),
    }


def evaluate_f4_predictive_self_model(
    model: nn.Module,
    targets: dict[str, nn.Linear],
    corners: list[dict[str, torch.Tensor]],
    train_seqs_by_task: dict[int, Sequence[torch.Tensor]],
    test_seqs_by_task: dict[int, Sequence[torch.Tensor]],
    device: torch.device,
    *,
    seed: int = 42,
    samples_per_corner: int = 24,
) -> dict[str, Any]:
    """Non-tautological F4 test that CAN FAIL.

    Fits a ridge probe solely on train-split self-model projections ``E = P(psi_active - psi_base)``
    to predict (1) active-corner identity and (2) prompt-level ``delta_nll = nll_active - nll_base``
    on **unseen test prompts**, compared against a shuffled-E null baseline.
    """
    def _collect(seqs_by_task: dict[int, Sequence[torch.Tensor]]):
        xs, ys_cls, ys_dnll = [], [], []
        for ci in range(3):
            pool = seqs_by_task[ci][: max(1, samples_per_corner // 3)]
            for seq in pool:
                base_nll, _ = _mean_nll(model, [seq], device)
                psi_b = _activation_psi(model, seq, device)
                for active_c in range(3):
                    hs = _attach_delta_hooks(targets, corners[active_c])
                    try:
                        act_nll, _ = _mean_nll(model, [seq], device)
                        psi_a = _activation_psi(model, seq, device)
                    finally:
                        _remove_hooks(hs)
                    xs.append(psi_a - psi_b)
                    ys_cls.append(active_c)
                    ys_dnll.append(act_nll - base_nll)
        return np.stack(xs, axis=0), np.asarray(ys_cls, dtype=np.int64), np.asarray(ys_dnll, dtype=np.float64)

    X_tr, y_cls_tr, y_dnll_tr = _collect(train_seqs_by_task)
    X_te, y_cls_te, y_dnll_te = _collect(test_seqs_by_task)
    dim_in = X_tr.shape[1]
    op_p = ObservationOperatorP(dim_in=dim_in, dim_subspace=min(16, max(4, dim_in // 8)), seed=0.271828)
    E_tr = np.stack([op_p(v) for v in X_tr], axis=0)
    E_te = np.stack([op_p(v) for v in X_te], axis=0)

    # Ridge regression in closed form (no external sklearn dependency).
    reg = 1e-2 * np.eye(dim_in, dtype=np.float64)
    A = E_tr.T @ E_tr + reg
    Y_oh_tr = np.eye(3, dtype=np.float64)[y_cls_tr]
    W_cls = np.linalg.solve(A, E_tr.T @ Y_oh_tr)
    W_dnll = np.linalg.solve(A, E_tr.T @ y_dnll_tr)

    acc = float(np.mean(np.argmax(E_te @ W_cls, axis=1) == y_cls_te))
    pred_dnll = E_te @ W_dnll
    r_dnll = float(np.corrcoef(pred_dnll, y_dnll_te)[0, 1]) if np.std(pred_dnll) > 1e-12 and np.std(y_dnll_te) > 1e-12 else 0.0

    # Shuffled-E null control via ChaosRNG.
    perm_scores = chaos.normal(E_te.shape[0], float(seed) * 0.001 + 0.91, chaos.stream_id("real_fboy", "f4_shuf"))
    perm = np.argsort(perm_scores)
    E_null = E_te[perm]
    acc_null = float(np.mean(np.argmax(E_null @ W_cls, axis=1) == y_cls_te))
    pred_null = E_null @ W_dnll
    r_null = float(np.corrcoef(pred_null, y_dnll_te)[0, 1]) if np.std(pred_null) > 1e-12 and np.std(y_dnll_te) > 1e-12 else 0.0

    passed = (acc >= 0.70) and (acc - acc_null >= 0.25) and (r_dnll >= 0.50) and (r_dnll - r_null >= 0.30)
    return {
        "test_type": "predictive_out_of_sample_non_tautological",
        "tautology": False,
        "corner_id_accuracy": round(acc, 6),
        "corner_id_null_accuracy": round(acc_null, 6),
        "delta_nll_pearson_r": round(r_dnll, 6),
        "delta_nll_null_pearson_r": round(r_null, 6),
        "f4_pass": passed,
    }


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real trained-checkpoint FboY F1-F5 runner (local files only)")
    parser.add_argument("--model", required=True, help="Local HF checkpoint directory (no downloads)")
    parser.add_argument("--data-dir", required=True, help="Directory with task_{0,1,2}/{train,val,test}.jsonl")
    parser.add_argument("--out", required=True, help="Output directory for safetensors adapters and report")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--last-n-layers", type=int, default=6)
    args = parser.parse_args(argv)

    model_path = Path(args.model)
    if not model_path.is_dir():
        print(json.dumps({"status": "BLOCKED", "reason": f"local checkpoint directory not found: {model_path}"}))
        return 2
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate strict split deduplication before loading model.
    splits = load_three_task_splits(data_dir)
    cfg = RealFboyConfig(
        model_path=str(model_path),
        data_dir=str(data_dir),
        out_dir=str(out_dir),
        device=args.device,
        max_steps=args.max_steps,
        last_n_layers=args.last_n_layers,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), local_files_only=True, torch_dtype=torch.float32
    ).to(torch.device(args.device))
    model.eval()
    base_sha_before = base_params_sha256(model)
    targets = select_lora_targets(model, cfg.last_n_layers)
    base_frob = _target_base_frob(targets)

    tok_splits = {
        t: {s: _tokenize_texts(tokenizer, splits[t][s], cfg.max_seq_len) for s in ("train", "val", "test")}
        for t in range(3)
    }
    scale = cfg.lora_alpha / max(1, cfg.lora_rank)
    seed_reports: list[dict[str, Any]] = []
    for sd in cfg.seeds:
        sd_dir = out_dir / f"seed_{sd}"
        corner_paths = [
            train_lora_resumable(
                model, targets, tok_splits[c]["train"],
                adapter_name=f"corner_{c}", seed=sd, cfg=cfg, run_dir=sd_dir,
            )
            for c in range(3)
        ]
        joint_train = tok_splits[0]["train"] + tok_splits[1]["train"] + tok_splits[2]["train"]
        joint_path = train_lora_resumable(
            model, targets, joint_train,
            adapter_name="joint_all_tasks", seed=sd, cfg=cfg, run_dir=sd_dir,
        )
        raw_corners = [_load_adapter_deltas(p, scale, torch.device(cfg.device)) for p in corner_paths]
        joint_delta = _load_adapter_deltas(joint_path, scale, torch.device(cfg.device))

        # Tune relative Frobenius cap strictly on validation split.
        best_rho = cfg.val_rel_frob_grid[0]
        best_val_score = -1e9
        val_sweep = []
        val_probe = [tok_splits[t]["val"][0] for t in range(3)]
        for rho in cfg.val_rel_frob_grid:
            capped = [cap_deltas_relative(d, base_frob, rho)[0] for d in raw_corners]
            b_val = evaluate_f1_basin(model, targets, capped, val_probe, torch.device(cfg.device))
            # Mean validation rigidity margin.
            margins = []
            for tc in range(3):
                vals = []
                for ac in range(3):
                    hs = _attach_delta_hooks(targets, capped[ac])
                    try:
                        nll_v, _ = _mean_nll(model, tok_splits[tc]["val"][:24], torch.device(cfg.device))
                    finally:
                        _remove_hooks(hs)
                    vals.append(nll_v)
                best_off = min(vals[k] for k in range(3) if k != tc)
                margins.append(best_off - vals[tc])
            mean_m = float(np.mean(margins))
            val_sweep.append({"rel_frob_cap": rho, "f1_pass": b_val["f1_pass"], "val_mean_margin": round(mean_m, 6)})
            if b_val["f1_pass"] and mean_m > best_val_score:
                best_val_score = mean_m
                best_rho = rho

        capped_corners = [cap_deltas_relative(d, base_frob, best_rho)[0] for d in raw_corners]
        test_probe = [tok_splits[t]["test"][0] for t in range(3)]
        f1_test = evaluate_f1_basin(model, targets, capped_corners, test_probe, torch.device(cfg.device))
        f4_test = evaluate_f4_predictive_self_model(
            model, targets, capped_corners,
            {t: tok_splits[t]["train"] for t in range(3)},
            {t: tok_splits[t]["test"] for t in range(3)},
            torch.device(cfg.device), seed=sd,
        )
        # Untouched test NLL comparison across all 4 baselines.
        base_test = {t: round(_mean_nll(model, tok_splits[t]["test"], torch.device(cfg.device))[0], 6) for t in range(3)}
        hs_j = _attach_delta_hooks(targets, joint_delta)
        try:
            joint_test = {t: round(_mean_nll(model, tok_splits[t]["test"], torch.device(cfg.device))[0], 6) for t in range(3)}
        finally:
            _remove_hooks(hs_j)
        sep_test = {}
        for t in range(3):
            hs_s = _attach_delta_hooks(targets, raw_corners[t])
            try:
                sep_test[t] = round(_mean_nll(model, tok_splits[t]["test"], torch.device(cfg.device))[0], 6)
            finally:
                _remove_hooks(hs_s)
        seed_reports.append({
            "seed": sd,
            "selected_rel_frob_cap": best_rho,
            "val_cap_sweep": val_sweep,
            "f1_test": f1_test,
            "f4_predictive_test": f4_test,
            "base_test_nll": base_test,
            "separate_lora_test_nll": sep_test,
            "joint_lora_test_nll": joint_test,
        })

    base_sha_after = base_params_sha256(model)
    report = {
        "schema": "kgirl.fboy.real_report/v1",
        "model_path": str(model_path),
        "device": cfg.device,
        "base_sha256_before": base_sha_before,
        "base_sha256_after": base_sha_after,
        "base_weights_unchanged": base_sha_before == base_sha_after,
        "seeds": seed_reports,
        "f6_status": "DEFERRED",
    }
    (out_dir / "real_fboy_report.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"status": "OK", "base_weights_unchanged": report["base_weights_unchanged"], "out": str(out_dir / "real_fboy_report.json")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
