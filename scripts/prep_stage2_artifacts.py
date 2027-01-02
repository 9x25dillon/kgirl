"""Produce Stage-2 swap-trial artifacts from a trained foundation checkpoint + leak-free SFT.

Fixes the three artifact-prep root causes of the initial Stage-2 REJECT:
  1. Warm-starts from a trained `small` foundation checkpoint (e.g. `runs/tauls/study2x2/small_s0.1618/best.pt`)
     and its matching `tokenizer.json` instead of 100-step cold random CPU init.
  2. Builds and leak-checks `stage2_sft.jsonl` (`kgirl.temper.gate.leaks == []`) and performs masked
     assistant-completion SFT (`--sft-steps`, fail-closed `ThermalGuard`) before `session_evolve` quantization.
  3. Runs an immediate held-out dev smoke check (`--smoke-items`) so broken grammar is caught in seconds.

Usage:
  PYTHONPATH=src python3 scripts/prep_stage2_artifacts.py [--work runs/tauls/stage2] [--device cuda]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atlas_roots() -> list[str]:
    db = sqlite3.connect(f"file:{Path.home() / '.kgirl' / 'atlas.db'}?mode=ro", uri=True)
    try:
        return [r[0] for r in db.execute("SELECT root FROM repos") if Path(r[0]).is_dir()]
    finally:
        db.close()


def default_foundation() -> tuple[Path | None, Path | None]:
    candidates = [
        (
            Path.home() / "work" / "kgirl-main" / "runs" / "tauls" / "study2x2" / "small_s0.1618" / "best.pt",
            Path.home() / "work" / "kgirl-main" / "runs" / "tauls" / "study2x2" / "tokenizer.json",
        ),
        (
            ROOT / "runs" / "tauls" / "study2x2" / "small_s0.1618" / "best.pt",
            ROOT / "runs" / "tauls" / "study2x2" / "tokenizer.json",
        ),
    ]
    for ckpt, tok in candidates:
        if ckpt.is_file() and tok.is_file():
            return ckpt, tok
    return None, None


def encode_sft_batch(rows: list[dict], tok, ctx: int, idxs: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode `<|system|>...\\n<|user|>...\\n<|assistant|><completion><|eot|>` trimmed to max sequence length in batch."""
    built: list[tuple[list[int], list[int], int]] = []
    max_len = 2
    for r_i in idxs:
        row = rows[r_i]
        prefix = f"<|system|>{row['system'].strip()}\n<|user|>{row['prompt']}\n<|assistant|>"
        p_ids = tok.encode(prefix)
        c_ids = tok.encode(row["completion"]) + [tok.eot]
        max_p = max(1, ctx - len(c_ids) - 1)
        p_ids = p_ids[-max_p:]
        seq = (p_ids + c_ids)[:ctx + 1]
        if len(seq) < 2:
            continue
        inp = seq[:-1]
        tgt = seq[1:]
        comp_start = max(0, len(p_ids) - 1)
        max_len = max(max_len, len(inp))
        built.append((inp, tgt, comp_start))

    xs = np.full((len(idxs), max_len), tok.eot, dtype=np.int64)
    ys = np.full((len(idxs), max_len), -1, dtype=np.int64)
    for b_i, (inp, tgt, comp_start) in enumerate(built):
        xs[b_i, :len(inp)] = inp
        for pos in range(comp_start, len(tgt)):
            ys[b_i, pos] = tgt[pos]
    return torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)


def run_masked_sft(model, tok, sft_rows: list[dict], *, steps: int, batch: int, lr: float,
                   device: torch.device, seed: float, tguard=None, log=print) -> dict:
    if steps <= 0 or not sft_rows:
        return {"steps": 0, "last_loss": None}
    from kgirl.evolve.chaos import ChaosRNG
    from kgirl.tauls.train import resolve_precision
    rng = ChaosRNG(seed=seed)
    model.train()
    amp_dtype = resolve_precision("auto", device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    last_loss = None
    for step in range(steps):
        if tguard is not None and step % 10 == 0:
            tguard.check(f"stage2_sft:step_{step}")
        idxs = [int(i) for i in rng.integers(len(sft_rows), size=batch)]
        xt, yt = encode_sft_batch(sft_rows, tok, model.cfg.ctx, idxs, device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda" and amp_dtype is not None)):
            loss = model(xt, yt, logits=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach())
        if (step + 1) % max(1, steps // 6) == 0 or step == 0:
            log(f"sft step {step + 1}/{steps}: loss={last_loss:.4f}")
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"steps": steps, "last_loss": round(last_loss, 4) if last_loss is not None else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", default="small")
    ap.add_argument("--work", default=str(ROOT / "runs" / "tauls" / "stage2"))
    ap.add_argument("--base-model", default="qwen2.5-coder:7b")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--init-tokenizer", default="")
    ap.add_argument("--sft-per-family", type=int, default=600)
    ap.add_argument("--sft-steps", type=int, default=800)
    ap.add_argument("--sft-batch", type=int, default=8)
    ap.add_argument("--sft-lr", type=float, default=2e-4)
    ap.add_argument("--distil-rounds", type=int, default=0,
                    help="HoloMemory raw-repo distillation rounds after SFT (default 0 so raw prose does not overwrite Jev SFT)")
    ap.add_argument("--smoke-items", type=int, default=12)
    a = ap.parse_args()

    work = Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    from scripts.build_stage2_sft import generate_stage2_sft_rows, verify_zero_leakage
    from kgirl.tauls.thermal import ThermalGuard, query_thermal_thresholds
    from kgirl.tauls.tokenizer import Tokenizer, train as train_tokenizer
    from kgirl.tauls.train import TrainConfig, load_model, model_config, resolve_device
    from kgirl.tauls.model import TAULS
    from kgirl.tauls.data import iter_documents
    from kgirl.tauls.weight_bank import QuantPolicy, WeightBank, dequantize_model, load_packed, quantize_model, save_packed

    dev = resolve_device(a.device)
    tguard = None
    if dev.type == "cuda" and a.sft_steps > 0:
        tguard = ThermalGuard(thresholds=query_thermal_thresholds(), log_fn=lambda *m: print(*m, flush=True), enabled=True)
        tguard.check("prep_stage2:start")

    # 1. Generate and strictly leak-check Stage-2 SFT corpus
    sft_rows = generate_stage2_sft_rows(count_per_family=a.sft_per_family)
    leak_audit = verify_zero_leakage(sft_rows)
    sft_path = work / "stage2_sft.jsonl"
    sft_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sft_rows), encoding="utf-8")

    # 2. Load warm-start foundation checkpoint + tokenizer (supports both train.py and weight_bank packed formats)
    auto_ckpt, auto_tok = default_foundation()
    init_ckpt = Path(a.init_ckpt) if a.init_ckpt else auto_ckpt
    init_tok = Path(a.init_tokenizer) if a.init_tokenizer else auto_tok

    if init_ckpt and init_ckpt.is_file() and init_tok and init_tok.is_file():
        tok = Tokenizer.load(init_tok)
        try:
            model, ck_meta = load_model(init_ckpt, dev)
        except KeyError:
            loaded_p, ck_meta = load_packed(init_ckpt, dev)
            model = dequantize_model(loaded_p).to(dev)
        warm_source = str(init_ckpt)
    else:
        roots = atlas_roots()
        docs = list(iter_documents(roots)) if roots else []
        texts = [d.framed() for d in docs] + [f"<|system|>{r['system']}\n<|user|>{r['prompt']}\n<|assistant|>{r['completion']}" for r in sft_rows]
        tok = train_tokenizer(texts, 8192)
        tc = TrainConfig(preset=a.preset, device=str(dev))
        model = TAULS(model_config(tc, tok.vocab_size)).to(dev)
        ck_meta = {}
        warm_source = "cold_bootstrap"

    # 3. Masked assistant-completion SFT
    sft_rep = run_masked_sft(
        model, tok, sft_rows,
        steps=a.sft_steps, batch=a.sft_batch, lr=a.sft_lr,
        device=dev, seed=0.4123, tguard=tguard, log=lambda *m: print(*m, flush=True),
    )

    # 4. Quantize & package tuned artifact directory + WeightBank control snapshot
    art = work / "artifacts" / "tuned"
    art.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    save_packed(art / "model.pt", model_cpu, meta={"stage2": "swap-trial-dense", "warm_source": warm_source})
    q_model, qrep = quantize_model(model_cpu, QuantPolicy())
    save_packed(art / "inference.pt", q_model, meta={"stage2": "swap-trial-tuned", "warm_source": warm_source})
    tok.save(art / "tokenizer.json")
    # Remove any stale raw-prose HoloMemory from earlier runs unless distil_rounds > 0 rebuilt it
    if a.distil_rounds <= 0:
        for stale in ("memory.npz", "memory.json"):
            (art / stale).unlink(missing_ok=True)

    bank = WeightBank(work / "artifacts" / "weights.db")
    try:
        bank.snapshot_dense(model_cpu, "stage2:sft-dense", meta={"warm_source": warm_source, "sft_steps": a.sft_steps})
    finally:
        bank.close()

    # 5. Immediate balanced smoke check across all 6 families via TAULSBackend
    smoke_summary = None
    if a.smoke_items > 0:
        from kgirl.harness.llm.base import Message
        from kgirl.temper.run import SYSTEM, make_backend
        from kgirl.temper.suite import build_stage2_suite, score_response
        tb = make_backend(f"tauls:{art}", device=str(dev))
        all_items = build_stage2_suite()
        per_fam = max(1, a.smoke_items // 6)
        by_fam: dict[str, dict] = {}
        tot_v = tot_s = tot_n = 0
        for fam in ("jev_open", "jev_search", "jev_edit", "jev_verify", "jev_done_guard", "smith_repair"):
            sub = [x for x in all_items if x.family == fam][:per_fam]
            fv = fs = 0
            for it in sub:
                is_fn = it.oracle.get("kind") == "python_fn"
                comp = tb.complete(
                    SYSTEM, [Message("user", it.text)],
                    max_tokens=96 if is_fn else 48,
                    temperature=0.1,
                    stop=["\n\n"] if is_fn else ["\n"],
                )
                sc = score_response(it, comp.text)
                fv += bool(sc["valid"])
                fs += bool(sc["success"])
            by_fam[fam] = {"n": len(sub), "valid": fv, "success": fs, "success_rate": round(fs / len(sub), 4)}
            tot_v += fv
            tot_s += fs
            tot_n += len(sub)
        smoke_summary = {
            "items": tot_n,
            "valid_rate": round(tot_v / max(1, tot_n), 4),
            "success_rate": round(tot_s / max(1, tot_n), 4),
            "by_family": by_fam,
        }

    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "device": str(dev),
        "preset": a.preset,
        "warm_source": warm_source,
        "sft_leak_audit": leak_audit,
        "sft_train": sft_rep,
        "smoke": smoke_summary,
        "tuned_artifact_dir": str(art),
        "tuned_artifact_sha256": sha256(art / "inference.pt"),
        "dense_artifact_sha256": sha256(art / "model.pt"),
        "tokenizer_sha256": sha256(art / "tokenizer.json"),
        "base_model": a.base_model,
        "quant_bytes_before": qrep.get("bytes_before"),
        "quant_bytes_after": qrep.get("bytes_after"),
        "wall_s": round(time.time() - t0, 1),
    }
    (work / "artifacts" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
