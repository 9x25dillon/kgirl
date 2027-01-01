"""End-of-session lifecycle routine for kgirl's self-evolving TA-ULS LLM.

Connects kgirl's databases (`Soup`, `ConversationStore`, `HoloStore`, `MatrixDB` / `WeightBank`, `HoloMemory`)
with `TAULS` to run a closed, monotone-gated upgrade cycle at the end of every session:

    1. Rebuild session SFT + optional HoloStore from Soup / ConversationStore / code roots
    2. Build or load Tokenizer + rebuild memory-mapped token shards (train.bin / val.bin)
    3. Load active model (or bootstrap from preset) and snapshot weights into `WeightBank` (`weights.db`)
    4. Rebuild `HoloMemory` and distill back into the model (`improve`, `accept_on="both"`)
    5. Diagnose weight-matrix rank distribution; adaptively grow/shrink capacity + short recovery fine-tune,
       gated on held-out validation half B (rolls back on violation)
    6. Rebuild final `HoloMemory` + fit free-energy gate; quantize / factor weights per layer distribution
       (`low_rank_svd`, `int4_outlier`, `int8_outlier`, `dense`) with monotone NLL verification
    7. Atomically promote `active/{model.pt, inference.pt, memory.npz, memory.json, tokenizer.json, manifest.json}`
       and record full provenance in `history.jsonl` and `weights.db`
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ..harness import sft as harness_sft
from ..harness.mind.evolve import export_chat_sft
from . import chaos
from .data import TokenData, build as build_data, iter_documents, iter_sft
from .holo import HoloMemory, MemoryConfig
from .improve import ImproveConfig, collect, half_b, improve, plain_nll, score as score_mem, seen_mask, token_stats
from .model import TAULS
from .morph import (
    MorphPolicy,
    diagnose_capacity,
    grow_depth,
    grow_width,
    shrink_depth,
    shrink_ranks,
    shrink_width,
)
from .tokenizer import Tokenizer, train as train_tokenizer
from .thermal import ThermalGuard, query_thermal_thresholds
from .train import CoherenceGuard, TrainConfig, load_model, model_config, resolve_device
from .weight_bank import QuantPolicy, WeightBank, dequantize_model, load_packed, quantize_model, save_packed


@dataclass
class SessionEvolveConfig:
    state_dir: str = "runs/tauls/lifecycle"
    roots: list[str] = field(default_factory=list)
    sft_paths: list[str] = field(default_factory=list)
    preset: str = "small"
    model_set: dict[str, Any] = field(default_factory=dict)
    vocab_size: int = 8192
    val_permille: int = 50
    device: str = "auto"
    warmup_steps: int = 100
    distil_rounds: int = 2
    distil_steps: int = 100
    memory_tokens: int = 65536
    eval_tokens: int = 16384
    batch: int = 8
    distil_positions: int = 256
    alpha: float = 0.5
    lr: float = 1e-4
    memory_cfg: dict[str, Any] = field(default_factory=lambda: {"max_depth": 2, "branching": 8, "rank": 64})
    morph_enabled: bool = True
    morph_action: str = "auto"         # auto | grow_width | grow_depth | shrink_width | shrink_depth | shrink_ranks | hold
    morph_recovery_steps: int = 40
    morph_recovery_lr: float = 2e-4
    min_morph_gain: float = 1e-4
    max_shrink_nll_delta: float = 0.02      # one shrink may cost this much NLL vs. its same-training control ...
    max_total_shrink_nll: float = 0.05      # ... and all accepted shrinks across generations at most this much
    morph_policy: dict[str, Any] = field(default_factory=dict)
    quant_enabled: bool = True
    max_quant_nll_delta: float = 0.03
    quant_policy: dict[str, Any] = field(default_factory=dict)
    rebuild_holo_store: bool = True
    thermal_guard: bool = True
    thermal_pause_c: float | None = None
    thermal_abort_c: float | None = None
    thermal_check_every: int = 10
    dry_run: bool = False
    seed: float = 0.4123

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SessionEvolveConfig":
        valid = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in valid})


@dataclass
class SessionEvolveReport:
    generation: int
    state_dir: str
    dry_run: bool = False
    sft_rows: int = 0
    holo_store: dict[str, Any] = field(default_factory=dict)
    data_meta: dict[str, Any] = field(default_factory=dict)
    baseline_nll: float | None = None
    post_distil_nll: float | None = None
    post_morph_nll: float | None = None
    final_dense_nll: float | None = None
    final_inference_nll: float | None = None
    distil_rounds_accepted: int = 0
    morph: dict[str, Any] = field(default_factory=dict)
    quant: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    thermal: dict[str, Any] = field(default_factory=dict)
    bank_head: str = ""
    active_dir: str = ""
    seconds: float = 0.0
    promoted: bool = False
    promote_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render(self) -> str:
        if self.dry_run:
            lines = [
                f"dry run (generation {self.generation} next) in {self.state_dir}: nothing changed",
                f"available SFT rows: {self.sft_rows}",
            ]
            if self.morph:
                lines.append(f"capacity diagnosis: {self.morph.get('action')} ({self.morph.get('reason', '')})")
            return "\n".join(lines)
        lines = [
            f"session evolution generation #{self.generation} -> {self.active_dir} ({self.seconds:.1f}s)",
            f"databases: SFT rows={self.sft_rows}, train tokens={self.data_meta.get('tokens', {}).get('train', 0):,}, "
            f"val tokens={self.data_meta.get('tokens', {}).get('val', 0):,}",
            f"val half-B NLL: base={_fmt(self.baseline_nll)} -> distil={_fmt(self.post_distil_nll)} "
            f"-> morph={_fmt(self.post_morph_nll)} -> inference={_fmt(self.final_inference_nll)}",
        ]
        if self.morph:
            lines.append(
                f"morph: action={self.morph.get('action')} changed={self.morph.get('changed')} "
                f"accepted={self.morph.get('accepted')} params={self.morph.get('params_before')}->{self.morph.get('params_after')}"
            )
        if self.quant:
            lines.append(
                f"quantize: ratio={self.quant.get('compression_ratio', 1.0):.2f}x "
                f"modes={self.quant.get('mode_counts', {})} kept_packed={self.quant.get('kept_packed', False)}"
            )
        if self.bank_head:
            lines.append(f"weight bank ledger head: {self.bank_head[:16]}...")
        return "\n".join(lines)


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.4f}"


def _next_generation(history_path: Path) -> tuple[int, list[dict[str, Any]]]:
    if not history_path.exists():
        return 1, []
    rows: list[dict[str, Any]] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return len(rows) + 1, rows


def _collect_session_sft(out_path: Path, soup, store, extra_paths: list[str]) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    if store is not None:
        tmp_chat = out_path.with_name(out_path.name + ".chat.tmp")
        export_chat_sft(store, tmp_chat)
        rows.extend(l for l in tmp_chat.read_text(encoding="utf-8").splitlines() if l.strip())
        tmp_chat.unlink(missing_ok=True)
    if soup is not None:
        for role in harness_sft.ROLES:
            for r in harness_sft.rows(soup, role):
                rows.append(json.dumps(r, ensure_ascii=False))
    for p in extra_paths:
        fp = Path(p)
        if fp.is_file():
            rows.extend(l for l in fp.read_text(encoding="utf-8").splitlines() if l.strip())
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    os.replace(tmp, out_path)
    return len(rows)


def _count_sft_sources(soup, store, extra_paths: list[str]) -> int:
    total = 0
    if store is not None:
        from ..harness.mind.evolve import iter_chat_sft
        total += sum(1 for _ in iter_chat_sft(store))
    if soup is not None:
        for role in harness_sft.ROLES:
            total += sum(1 for _ in harness_sft.rows(soup, role))
    for p in extra_paths:
        fp = Path(p)
        if fp.is_file():
            total += sum(1 for l in fp.read_text(encoding="utf-8").splitlines() if l.strip())
    return total


def _maybe_rebuild_holo_store(kgirl_home: str | Path | None) -> dict[str, Any]:
    if not kgirl_home:
        return {"rebuilt": False, "reason": "no kgirl_home"}
    home = Path(kgirl_home)
    try:
        from ..harness.holo.build import build as build_holo_store, locate
        locate(home)
        rep = build_holo_store(home)
        return {"rebuilt": True, "entities": rep.get("entities"), "chunks": rep.get("chunks"),
                "overlaps": rep.get("overlaps")}
    except FileNotFoundError as exc:
        return {"rebuilt": False, "reason": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {"rebuilt": False, "reason": f"error: {exc}"}


def _train_steps(model: TAULS, data: TokenData, steps: int, lr: float, batch: int,
                 device: torch.device, seed: float, tag: str,
                 tguard: ThermalGuard | None = None, check_every: int = 10) -> dict[str, Any]:
    """Run `steps` chaos-sampled optimization steps with CoherenceGuard and ThermalGuard."""
    if steps <= 0 or data.tokens("train") <= model.cfg.ctx + 1:
        return {"steps": 0}
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    guard = CoherenceGuard(warmup=min(10, max(2, steps // 4)))
    taken = 0
    last_loss = float("nan")
    every = max(1, int(check_every))
    stream_seed = (seed + 0.137 * (sum(ord(c) for c in tag) % 97)) % 1.0 or 0.4123
    for step in range(steps):
        if tguard is not None and step % every == 0:
            tguard.check(f"{tag}:step_{step}")
        x, y = data.windows("train", step, batch, model.cfg.ctx, stream_seed)
        xt = torch.from_numpy(x).to(device)
        yt = torch.from_numpy(y).to(device)
        out = model(xt, yt, logits=False)
        loss = out.loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        state, _ = guard.decide(gnorm, float(loss.detach()))
        guard.absorb(state, gnorm)
        if state == "CRITICAL":
            opt.zero_grad(set_to_none=True)
            continue
        if state == "LOW":
            for pg in opt.param_groups:
                pg["lr"] = lr * 0.5
        else:
            for pg in opt.param_groups:
                pg["lr"] = lr
        opt.step()
        taken += 1
        last_loss = float(loss.detach())
    return {"steps": taken, "skipped": guard.skips, "last_loss": last_loss}


def _eval_half_b(model: TAULS, data: TokenData, eval_tokens: int, batch: int,
                 device: torch.device) -> tuple[dict[str, float], np.ndarray | None]:
    ctx = model.cfg.ctx
    val_n = data.tokens("val")
    if val_n <= ctx + 1:
        return {"all": float("nan")}, None
    eff_eval = min(eval_tokens, max(ctx * 2, val_n - 1))
    seen = seen_mask(data, "val", eff_eval, ctx) if val_n >= max(16, ctx + 1) else None
    nll = plain_nll(model, data, "val", eff_eval, batch, device)
    return half_b(nll, seen), seen


def _shrink_spent(history: list[dict[str, Any]]) -> float:
    """NLL already given up by accepted shrinks in earlier generations. Each session re-measures its baseline on a
    rebuilt validation set, so per-session gates alone can't see losses that add up across sessions."""
    return sum(float((h.get("morph") or {}).get("shrink_cost") or 0.0)
               for h in history if (h.get("morph") or {}).get("accepted"))


def _is_plateaued(history: list[dict[str, Any]], min_gain: float) -> bool:
    if len(history) < 2:
        return False
    prev = history[-2].get("final_dense_nll")
    curr = history[-1].get("final_dense_nll")
    if prev is None or curr is None:
        return False
    return (prev - curr) < (2.0 * min_gain)


KEEP_GENERATIONS = 3     # generation folders kept on disk (the live one is never removed)


def _point_active(active: Path, target: Path) -> None:
    """Atomically make `active` a symlink to `target` (relative, so the state folder can be moved)."""
    tmp = active.with_name(f".{active.name}.tmp")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    tmp.symlink_to(os.path.relpath(target, active.parent))
    os.replace(tmp, active)


def _adopt_legacy_active(active: Path, legacy: Path) -> None:
    """Older state folders kept `active` as a real directory: move it into generations/ and symlink to it."""
    if active.is_dir() and not active.is_symlink():
        legacy.parent.mkdir(parents=True, exist_ok=True)
        if legacy.exists():
            legacy = legacy.with_name(f"{legacy.name}-legacy")
        os.replace(active, legacy)
        _point_active(active, legacy)


def _prune_generations(gens: Path, active: Path, keep: int, previous: Path | None = None) -> None:
    """Remove all but the newest `keep` generation folders, never the one `active` points at, nor `previous`:
    the generation it replaced, which the caller may still roll back to."""
    protected = {active.resolve(), previous.resolve() if previous is not None else None}
    folders = sorted(p for p in gens.iterdir() if p.is_dir() and not p.is_symlink())
    for p in folders[:-keep] if keep > 0 else folders:
        if p.resolve() not in protected and p.parent == gens:
            shutil.rmtree(p)


def _promotion_decision(report: SessionEvolveReport, *, had_active: bool) -> tuple[bool, str]:
    """May this session's generation replace the live one? Only when one of its own gated steps (a distillation
    round or a capacity morph) was accepted, or when there is no live model yet. A session where every step was
    rejected still requantizes and rebuilds memory from this session's data alone, which is not an improvement:
    with a small corpus it is a much smaller memory."""
    if not had_active:
        return True, "bootstrap: no live generation"        # nothing to protect; callers judge NaN themselves
    if report.final_inference_nll is None or not np.isfinite(report.final_inference_nll):
        return False, "final evaluation is not finite"
    if report.distil_rounds_accepted > 0:
        return True, f"{report.distil_rounds_accepted} distillation round(s) accepted"
    if report.morph.get("accepted"):
        return True, f"capacity morph {report.morph.get('action')} accepted"
    return False, "no distillation round or morph was accepted; live generation kept"


def _atomic_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def run_session_evolve(cfg: SessionEvolveConfig, *, soup=None, store=None,
                       kgirl_home: str | Path | None = None, log: Callable = print,
                       thermal_guard_obj: ThermalGuard | None = None) -> SessionEvolveReport:
    """Execute one full end-of-session database rebuild, distillation, morphing, quantization, and promotion."""
    t0 = time.perf_counter()
    root = Path(cfg.state_dir)
    active_dir = root / "active"
    history_path = root / "history.jsonl"
    gen, history = _next_generation(history_path)
    report = SessionEvolveReport(generation=gen, state_dir=str(root), dry_run=cfg.dry_run,
                                 active_dir=str(active_dir))

    if cfg.dry_run:
        report.sft_rows = _count_sft_sources(soup, store, cfg.sft_paths)
        mpolicy = MorphPolicy(**cfg.morph_policy) if cfg.morph_policy else MorphPolicy()
        ckpt = active_dir / "model.pt"
        if ckpt.exists():
            dev = resolve_device(cfg.device)
            model, _ = load_packed(ckpt, dev)
            report.morph = diagnose_capacity(model, mpolicy, plateaued=_is_plateaued(history, cfg.min_morph_gain))
        else:
            report.morph = {"action": "bootstrap", "reason": f"no active model at {ckpt}"}
        if thermal_guard_obj is not None:
            thermal_guard_obj.check("dry_run")
            report.thermal = thermal_guard_obj.provenance()
        report.seconds = round(time.perf_counter() - t0, 2)
        return report

    root.mkdir(parents=True, exist_ok=True)
    gens_dir = root / "generations"
    _adopt_legacy_active(active_dir, gens_dir / f"gen_{gen - 1:04d}")
    gen_dir = gens_dir / f"gen_{gen:04d}"
    if active_dir.exists() and active_dir.resolve() == gen_dir.resolve():
        gen_dir = gen_dir.with_name(f"{gen_dir.name}-{int(time.time())}")  # promoted before a crash; never overwrite live
    elif gen_dir.exists():
        shutil.rmtree(gen_dir)                                              # leftovers of a crashed, unpromoted attempt
    gen_dir.mkdir(parents=True)
    session_dir = root / "sessions" / f"session_{gen:04d}"
    session_dir.mkdir(parents=True, exist_ok=True)

    # 1. Databases part 1: session SFT + optional HoloStore
    sft_file = session_dir / "session_sft.jsonl"
    report.sft_rows = _collect_session_sft(sft_file, soup, store, cfg.sft_paths)
    if cfg.rebuild_holo_store:
        report.holo_store = _maybe_rebuild_holo_store(kgirl_home)

    # 2. Databases part 2: tokenizer + memory-mapped token shards
    tok_path = active_dir / "tokenizer.json"
    sft_arg = sft_file if report.sft_rows > 0 else None
    if tok_path.exists():
        tok = Tokenizer.load(tok_path)
        shutil.copy2(tok_path, gen_dir / "tokenizer.json")
    else:
        docs = list(iter_documents(cfg.roots)) if cfg.roots else []
        if sft_arg is not None:
            docs.extend(iter_sft(sft_arg))
        if not docs:
            raise ValueError("session_evolve needs at least one document in roots or SFT sources")
        tok = train_tokenizer((d.framed() for d in docs), cfg.vocab_size)
        tok.save(gen_dir / "tokenizer.json")

    data_dir = root / "data"
    report.data_meta = build_data(cfg.roots, tok, data_dir, val_permille=cfg.val_permille, sft=sft_arg, log=log)
    data = TokenData(data_dir)

    # 3. Load active model or bootstrap from preset, then snapshot into WeightBank
    dev = resolve_device(cfg.device)
    tguard = thermal_guard_obj
    if tguard is None and cfg.thermal_guard and dev.type == "cuda":
        tguard = ThermalGuard(
            thresholds=query_thermal_thresholds(pause_c=cfg.thermal_pause_c, abort_c=cfg.thermal_abort_c),
            log_fn=log,
            enabled=True,
        )
    if tguard is not None:
        tguard.check("pre_session")

    model_ckpt = active_dir / "model.pt"
    if model_ckpt.exists():
        loaded, _ = load_packed(model_ckpt, dev)
        model = dequantize_model(loaded)
    else:
        tc = TrainConfig(preset=cfg.preset, model=cfg.model_set, device=cfg.device)
        mcfg = model_config(tc, tok.vocab_size)
        model = TAULS(mcfg).to(dev)
        _train_steps(model, data, cfg.warmup_steps, max(cfg.lr, 1e-3), cfg.batch, dev, cfg.seed, f"boot:{gen}",
                     tguard=tguard, check_every=cfg.thermal_check_every)

    bank = WeightBank(root / "weights.db")
    try:
        bank.snapshot_dense(model, f"session:{gen}:base", meta={"generation": gen})
        base_b, seen = _eval_half_b(model, data, cfg.eval_tokens, cfg.batch, dev)
        base_nll = base_b["all"]
        report.baseline_nll = base_nll

        # 4. HoloMemory rebuild + distillation (`improve`)
        cur_nll = base_nll
        train_n = data.tokens("train")
        ctx = model.cfg.ctx
        if cfg.distil_rounds > 0 and train_n > ctx * 3 + 2 and data.tokens("val") > ctx + 1:
            eff_mem_toks = min(cfg.memory_tokens, max(ctx * 2, (train_n - ctx - 2) // 2))
            eff_eval_toks = min(cfg.eval_tokens, max(ctx * 2, data.tokens("val") - 1))
            ic = ImproveConfig(
                rounds=cfg.distil_rounds,
                depths=[2, 2, 3, 4],
                memory_tokens=eff_mem_toks,
                eval_tokens=eff_eval_toks,
                distil_steps=cfg.distil_steps,
                batch=cfg.batch,
                distil_positions=cfg.distil_positions,
                alpha=cfg.alpha,
                lr=cfg.lr,
                seed=cfg.seed,
                memory=dict(cfg.memory_cfg),
            )
            imp_rec = improve(model, data, ic, session_dir / "improve", dev, log=log,
                              ckpt={"tokenizer_sha": tok.sha, "step": gen},
                              tguard=tguard, check_every=cfg.thermal_check_every)
            report.distil_rounds_accepted = sum(1 for r in imp_rec["rounds"] if r["accepted"])
            cur_nll = float(imp_rec["final_val_B_nll"])
        report.post_distil_nll = cur_nll

        # 5. Capacity morphing + recovery + monotone gate
        mpolicy = MorphPolicy(**cfg.morph_policy) if cfg.morph_policy else MorphPolicy()
        plateaued = _is_plateaued(history, cfg.min_morph_gain)
        diag = diagnose_capacity(model, mpolicy, plateaued=plateaued)
        chosen = diag["action"] if cfg.morph_action == "auto" else cfg.morph_action
        morph_info: dict[str, Any] = {
            **diag,
            "action": chosen,
            "changed": False,
            "accepted": False,
            "params_before": model.num_params(),
            "params_after": model.num_params(),
        }
        if cfg.morph_enabled and chosen != "hold":
            saved_model = copy.deepcopy(model)
            if chosen == "grow_width":
                cand, mrep = grow_width(model, policy=mpolicy, seed=cfg.seed)
            elif chosen == "grow_depth":
                cand, mrep = grow_depth(model, policy=mpolicy)
            elif chosen == "shrink_width":
                cand, mrep = shrink_width(model, policy=mpolicy)
            elif chosen == "shrink_depth":
                cand, mrep = shrink_depth(model, policy=mpolicy)
            elif chosen == "shrink_ranks":
                cand, mrep = shrink_ranks(model, energy_keep=mpolicy.shrink_rank_energy)
            else:
                cand, mrep = model, {"action": chosen, "changed": False, "reason": f"unknown action {chosen!r}"}
            morph_info.update(mrep)
            if mrep.get("changed"):
                tag = f"morph:{gen}:{chosen}"
                _train_steps(cand, data, cfg.morph_recovery_steps, cfg.morph_recovery_lr, cfg.batch, dev,
                             cfg.seed, tag, tguard=tguard, check_every=cfg.thermal_check_every)
                after_b, _ = _eval_half_b(cand, data, cfg.eval_tokens, cfg.batch, dev)
                after_nll = after_b["all"]
                # Control arm: the unmorphed model gets the same recovery steps on the same batches (same tag),
                # so a morph is credited only with what the resize did, not with the extra training.
                control = copy.deepcopy(saved_model)
                _train_steps(control, data, cfg.morph_recovery_steps, cfg.morph_recovery_lr, cfg.batch, dev,
                             cfg.seed, tag, tguard=tguard, check_every=cfg.thermal_check_every)
                control_nll = _eval_half_b(control, data, cfg.eval_tokens, cfg.batch, dev)[0]["all"]
                del control
                morph_info["val_nll_before"] = cur_nll
                morph_info["val_nll_after"] = after_nll
                morph_info["val_nll_control"] = control_nll
                is_shrink = chosen.startswith("shrink_")
                if is_shrink:
                    size_ok = (chosen == "shrink_ranks") or (mrep["params_after"] < mrep["params_before"])
                    cost = max(0.0, float(after_nll) - float(control_nll)) if np.isfinite(control_nll) else float("inf")
                    spent = _shrink_spent(history)
                    morph_info["shrink_cost"] = cost
                    morph_info["shrink_spent_before"] = spent
                    accepted = (np.isfinite(after_nll) and size_ok and cost <= cfg.max_shrink_nll_delta
                                and spent + cost <= cfg.max_total_shrink_nll)
                else:
                    accepted = (np.isfinite(after_nll) and np.isfinite(control_nll)
                                and after_nll < control_nll - cfg.min_morph_gain)
                morph_info["accepted"] = bool(accepted)
                if accepted:
                    model = cand
                    cur_nll = float(after_nll)
                    bank.record_event("weights.morph", {
                        "generation": gen, "action": chosen, "params_before": mrep["params_before"],
                        "params_after": mrep["params_after"], "nll_before": morph_info["val_nll_before"],
                        "nll_after": cur_nll,
                    })
                else:
                    model = saved_model
                    morph_info["params_after"] = model.num_params()
                    bank.record_event("weights.rollback", {
                        "generation": gen, "action": chosen, "reason": "did not clear monotone gate",
                        "nll_before": cur_nll, "nll_after": after_nll,
                    })
        report.morph = morph_info
        report.post_morph_nll = cur_nll
        report.final_dense_nll = cur_nll
        bank.snapshot_dense(model, f"session:{gen}:winner", meta={"generation": gen, "val_nll": cur_nll})

        # 6. Rebuild final HoloMemory + fit free-energy gate
        mem_payload: dict[str, Any] = {}
        mem_obj: HoloMemory | None = None
        if train_n > model.cfg.ctx + 1 and data.tokens("val") > model.cfg.ctx + 1:
            mcfg = MemoryConfig(**cfg.memory_cfg)
            mem_obj = HoloMemory(model.cfg.d_model, model.cfg.vocab_size, mcfg)
            eff_mem = min(cfg.memory_tokens, max(model.cfg.ctx * 2, train_n - model.cfg.ctx - 1))
            eff_eval = min(cfg.eval_tokens, max(model.cfg.ctx * 2, data.tokens("val") - 1))
            z, y = collect(model, mem_obj, data, "train", eff_mem, cfg.batch, dev)
            mem_obj.build(z, y)
            mem_score = score_mem(token_stats(model, mem_obj, data, "val", eff_eval, cfg.batch, dev), seen)
            mem_payload = {"memory": mem_obj.summary(), "score": mem_score, "gate": mem_score["gate"]}
        report.memory = mem_payload

        # 7. Distribution-aware quantization + inference gate
        inf_model = model
        inf_nll = cur_nll
        quant_info: dict[str, Any] = {"enabled": cfg.quant_enabled, "kept_packed": False}
        if cfg.quant_enabled:
            qpolicy = QuantPolicy(**cfg.quant_policy) if cfg.quant_policy else QuantPolicy()
            qmodel, qrep = quantize_model(model, qpolicy, bank=bank, label=f"session:{gen}:quant")
            qb, _ = _eval_half_b(qmodel, data, cfg.eval_tokens, cfg.batch, dev)
            qnll = qb["all"]
            if np.isfinite(qnll) and qnll <= cur_nll + cfg.max_quant_nll_delta:
                inf_model = qmodel
                inf_nll = float(qnll)
                quant_info = {**qrep, "kept_packed": True, "val_nll": inf_nll}
            elif qpolicy.allow_int4:
                fallback_policy = QuantPolicy(**{**asdict(qpolicy), "allow_int4": False})
                qmodel2, qrep2 = quantize_model(model, fallback_policy, bank=bank, label=f"session:{gen}:quant-int8")
                qb2, _ = _eval_half_b(qmodel2, data, cfg.eval_tokens, cfg.batch, dev)
                qnll2 = qb2["all"]
                if np.isfinite(qnll2) and qnll2 <= cur_nll + cfg.max_quant_nll_delta:
                    inf_model = qmodel2
                    inf_nll = float(qnll2)
                    quant_info = {**qrep2, "kept_packed": True, "fallback": "int8", "val_nll": inf_nll}
                else:
                    quant_info = {**qrep2, "kept_packed": False, "reason": "quantized NLL exceeded delta",
                                  "val_nll": qnll2}
            else:
                quant_info = {**qrep, "kept_packed": False, "reason": "quantized NLL exceeded delta", "val_nll": qnll}
        report.quant = quant_info
        report.final_inference_nll = inf_nll

        # 8. Write the whole generation into its own folder, then promote it with one atomic symlink swap, so a
        #    reader of `active` sees either the old generation or the new one, never a mix.
        _atomic_torch(gen_dir / "model.pt", {
            "model": model.state_dict(),
            "model_config": model.cfg.to_dict(),
            "train_config": {},
            "tokenizer_sha": tok.sha,
            "step": gen,
            "best_val": cur_nll,
            "time": time.time(),
        })
        save_packed(gen_dir / "inference.pt", inf_model, meta={
            "generation": gen, "tokenizer_sha": tok.sha, "val_nll": inf_nll, "quant": quant_info,
        })
        if mem_obj is not None:
            mem_obj.save(gen_dir / "memory.npz")
            _atomic_json(gen_dir / "memory.json", mem_payload)

        if tguard is not None:
            tguard.check("post_session")
            report.thermal = tguard.provenance()
        else:
            report.thermal = {"available": False, "enabled": cfg.thermal_guard}

        report.seconds = round(time.perf_counter() - t0, 2)
        report.bank_head = bank.record_event("session.complete", {
            "generation": gen,
            "baseline_nll": report.baseline_nll,
            "final_dense_nll": report.final_dense_nll,
            "final_inference_nll": report.final_inference_nll,
            "morph_action": report.morph.get("action"),
            "morph_accepted": report.morph.get("accepted"),
            "kept_packed": report.quant.get("kept_packed"),
            "thermal": report.thermal,
        })
        previous = active_dir.resolve() if active_dir.exists() else None
        report.promoted, report.promote_reason = _promotion_decision(report, had_active=previous is not None)
        log(f"promotion: {'yes' if report.promoted else 'no'} ({report.promote_reason})")
        if report.promoted:
            _atomic_json(gen_dir / "manifest.json", report.to_dict())
            _point_active(active_dir, gen_dir)
        else:
            shutil.rmtree(gen_dir)        # the weights stay in weights.db (session snapshots); nothing is live from it
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(report.to_dict(), default=float) + "\n")
        _prune_generations(gens_dir, active_dir, KEEP_GENERATIONS, previous)
        return report
    finally:
        bank.close()
