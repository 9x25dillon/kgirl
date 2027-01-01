"""Pre-registered TA-ULS v2 2x2 falsification study driver (docs/tauls/README.md section 6).

Arms: small (TA-ULS flat), small-baseline (plain flat), small-hrm-tauls (TA-ULS HRM 2x2),
small-hrm (plain HRM 2x2). Equal token budget per run, 3 fractional chaos seeds.

Fixes vs initial Stage-B run:
  1. Accounts for `accum` (gradient accumulation micro-batches, default 4) when computing optimizer
     `steps = budget // (batch * accum * ctx)`, while providing `--match-legacy-steps 3540` when
     extending completed legacy 3,540-step (`116M`-token) flat runs for exact token parity.
  2. Applies HRM-safe optimization defaults (`lr=2.5e-4, min_lr=2.5e-5, warmup=250, eval_every=250`)
     on hierarchical presets (`h_cycles > 0`) alongside `model.py`'s variance-preserving recurrence
     scaling, preventing the step-380 `lr=4.56e-4` divergence and ensuring `best.pt` is written at step 250.
  3. Decoupled from Stage-2 specialist swap: requires only GPU idle + ThermalGuard.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SEEDS = (0.1618033988749895, 0.4142135623730951, 0.7320508075688772)
ARMS = ("small", "small-baseline", "small-hrm-tauls", "small-hrm")


def atlas_roots() -> list[str]:
    db = sqlite3.connect(f"file:{Path.home() / '.kgirl' / 'atlas.db'}?mode=ro", uri=True)
    try:
        return [r[0] for r in db.execute("SELECT root FROM repos") if Path(r[0]).is_dir()]
    finally:
        db.close()


def run_cli(args: list[str], log_path: Path) -> int:
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    with open(log_path, "a", encoding="utf-8") as log:
        return subprocess.call([sys.executable, "-m", "kgirl.tauls", *args], env=env,
                               stdout=log, stderr=subprocess.STDOUT, cwd=str(ROOT))


def ensure_data(roots: list[str], work: Path, vocab: int) -> Path:
    data = work / "data"
    if (data / "meta.json").exists():
        return data
    tok = work / "tokenizer.json"
    if not tok.exists():
        if run_cli(["tokenizer", "--roots", *roots, "--vocab", str(vocab), "--out", str(tok)],
                   work / "tokenizer.log") != 0:
            raise SystemExit("tokenizer build failed; see tokenizer.log")
    if run_cli(["data", "--roots", *roots, "--tokenizer", str(tok), "--out", str(data)],
               work / "data.log") != 0:
        raise SystemExit("data build failed; see data.log")
    return data


def gpu_temperature_c() -> float | None:
    """Read the peak GPU temperature without loading a model; missing telemetry fails closed."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3,
        )
        values = [float(line.strip()) for line in proc.stdout.splitlines() if line.strip()]
        return max(values) if values else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def cooling_pause(log_path: Path, *, pause_c: float = 78.0, resume_c: float = 72.0,
                  timeout_s: float = 600.0) -> bool:
    """Wait for a safe resume point, or skip the arm when cooling telemetry is unavailable."""
    temp = gpu_temperature_c()
    if temp is None:
        log_path.write_text("cooling skip: GPU temperature unavailable (fail-closed)\n", encoding="utf-8")
        return False
    if temp < pause_c:
        return True
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"cooling pause: {temp:.1f} C >= {pause_c:.1f} C; waiting for <= {resume_c:.1f} C\n")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        time.sleep(5.0)
        temp = gpu_temperature_c()
        if temp is not None and temp <= resume_c:
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(f"cooling resume: {temp:.1f} C\n")
            return True
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("cooling skip: resume temperature was not reached before timeout\n")
    return False


def last_tok_s(out: Path) -> float | None:
    m = out / "metrics.jsonl"
    if not m.exists():
        return None
    val = None
    for line in m.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if "tok_s" in rec:
            val = float(rec["tok_s"])
    return val


def compute_step_budget(budget_tokens: int, batch: int, accum: int, ctx: int,
                        *, shakedown: bool = False, match_legacy_steps: int = 0) -> tuple[int, int]:
    """Return `(steps, actual_tokens_seen)` accounting for `accum` micro-batches per optimizer step."""
    tokens_per_step = max(1, int(batch) * max(1, int(accum)) * int(ctx))
    if shakedown:
        return 100, 100 * tokens_per_step
    if match_legacy_steps > 0:
        return int(match_legacy_steps), int(match_legacy_steps) * tokens_per_step
    steps = max(1, int(budget_tokens) // tokens_per_step)
    return steps, steps * tokens_per_step


def train_overrides_for_preset(preset_cfg, steps: int, seed: float, batch: int, accum: int) -> list[str]:
    overrides = [f"steps={steps}", f"seed={seed}", f"batch={batch}", f"accum={accum}", "device=cuda"]
    if preset_cfg.h_cycles > 0:
        warmup = min(250, max(20, steps // 4))
        eval_every = min(250, max(50, steps // 2))
        overrides.extend(["lr=0.00025", "min_lr=0.000025", f"warmup={warmup}", f"eval_every={eval_every}"])
    return overrides


def eval_bpb(ckpt: Path, data: Path, work: Path) -> float:
    log = work / f"eval_{ckpt.parent.name}.log"
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    proc = subprocess.run([sys.executable, "-m", "kgirl.tauls", "eval", "--ckpt", str(ckpt),
                           "--data", str(data), "--device", "cuda"],
                          env=env, capture_output=True, text=True, cwd=str(ROOT), timeout=1800)
    log.write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise SystemExit(f"eval failed for {ckpt}; see {log}")
    return float(json.loads(proc.stdout)["bpb"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default=str(ROOT / "runs" / "tauls" / "study2x2"))
    ap.add_argument("--roots", nargs="*", default=None)
    ap.add_argument("--budget", type=int, default=29_000_000, help="tokens SEEN per run (including accum)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--match-legacy-steps", type=int, default=0,
                    help="Set to 3540 to match completed legacy flat runs' exact 116M-token step count")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--seeds", nargs="*", type=float, default=list(SEEDS))
    ap.add_argument("--presets", nargs="*", default=list(ARMS))
    ap.add_argument("--shakedown", action="store_true", help="L0 pipeline proof: tiny, 100 steps, 1 seed")
    a = ap.parse_args()
    if a.shakedown:
        a.presets, a.seeds, a.budget = ["tiny"], list(SEEDS)[:1], 0
    work = Path(a.work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    roots = a.roots or atlas_roots()
    data = ensure_data(roots, work, a.vocab)
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    fresh = int(meta["tokens"]["train"])
    from kgirl.tauls.model import PRESETS
    report = {
        "pre_registered": True,
        "requested_budget_tokens": a.budget,
        "accum": a.accum,
        "match_legacy_steps": a.match_legacy_steps,
        "fresh_train_tokens": fresh,
        "roots": len(roots),
        "runs": [],
    }
    for preset in a.presets:
        pcfg = PRESETS[preset]
        steps, actual_tokens = compute_step_budget(
            a.budget, a.batch, a.accum, pcfg.ctx,
            shakedown=a.shakedown, match_legacy_steps=a.match_legacy_steps,
        )
        for seed in a.seeds:
            name = f"{preset}_s{seed:.4f}"
            out = work / name
            cooling_log = work / f"{name}.cooling.log"
            if not cooling_pause(cooling_log):
                report["runs"].append({"preset": preset, "seed": seed, "steps": steps,
                                       "tokens_seen": actual_tokens, "status": "skipped_cooling",
                                       "cooling_log": str(cooling_log)})
                continue
            t0 = time.time()
            overrides = train_overrides_for_preset(pcfg, steps, seed, a.batch, a.accum)
            rc = run_cli(["train", "--preset", preset, "--data", str(data), "--out", str(out),
                          "--auto-batch", "--train-set", *overrides,
                          "--set", f"init_seed={seed}"], work / f"{name}.log")
            wall = time.time() - t0
            rec = {"preset": preset, "seed": seed, "steps": steps, "tokens_seen": actual_tokens,
                   "epochs": round(actual_tokens / max(1, fresh), 2), "wall_s": round(wall, 1),
                   "exit": rc, "tok_s": last_tok_s(out)}
            if rc != 0:
                rec["aborted"] = True
                report["runs"].append(rec)
                report["stopped"] = f"{name} exited {rc} (thermal fail-closed or error); study halted"
                break
            checkpoint = out / "best.pt"
            if not checkpoint.is_file():
                rec["status"] = "aborted_no_checkpoint"
                report["runs"].append(rec)
                report["stopped"] = f"{name} completed without best.pt; study halted"
                break
            rec["val_bpb"] = eval_bpb(checkpoint, data, work)
            report["runs"].append(rec)
            print(f"{name}: bpb {rec['val_bpb']:.4f} tok/s {rec['tok_s']} epochs {rec['epochs']}", flush=True)
        if report.get("stopped"):
            break
    done = [r for r in report["runs"] if "val_bpb" in r]
    by = {(r["preset"], r["seed"]): r["val_bpb"] for r in done}
    verdicts = {}
    for tauls, plain in (("small", "small-baseline"), ("small-hrm-tauls", "small-hrm")):
        diffs = [by[(plain, s)] - by[(tauls, s)] for s in a.seeds if (plain, s) in by and (tauls, s) in by]
        if len(diffs) == len(a.seeds) and diffs:
            mean = sum(diffs) / len(diffs)
            spread = max(diffs) - min(diffs)
            verdicts[f"{tauls}_vs_{plain}"] = {"mean_gain_bpb": mean, "seed_spread": spread,
                                               "adds_value": mean > spread}
    report["falsification"] = verdicts
    (work / "study_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(verdicts, indent=2))
    return 0 if not report.get("stopped") else 1


if __name__ == "__main__":
    raise SystemExit(main())
