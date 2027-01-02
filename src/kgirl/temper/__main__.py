"""`python -m kgirl.temper gate|plan|suite|run|shadow` — the model-swap gate, exact-power planner, Stage-2 suite, and eval runner.

    gate   --eval runs.jsonl [--suite suite.jsonl] [--train sft.jsonl ...] [--no-training]
           [--shadow shadow.jsonl] [--artifact SHA] [--out report.json]
    plan   --delta 0.05 [--discordance 0.2] [--asymptotic]   |   --items 219 [--discordance 0.2] [--asymptotic]
    suite  [--out runs/temper/stage2_suite.jsonl] [--train sft.jsonl ...] [--verify]
    run    --backend ollama:<model>|tauls:<dir> --arm base|tuned --out rows.jsonl [--artifact SHA]
           [--temps 0.1 0.5 0.9] [--seeds ...] [--limit N (smoke only)]
    shadow --base ollama:<model> --tuned tauls:<dir> --goals goals.jsonl --out shadow.jsonl

File formats (JSON lines):
    runs     {"item", "family", "arm": "base"|"tuned", "seed", "temperature", "valid", "success", "artifact"}
    suite    {"item", "family", "text"}            the held-out items, checked for leakage into training
    train    rows from `python -m kgirl.harness soup export-sft --role ...`
    shadow   {"item", "base", "tuned"}             parsed decisions of both models on unscored traffic

Exit status: 0 ACCEPT / OK, 1 REJECT / FAIL, 2 INCOMPLETE.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .gate import (
    GateConfig,
    connor_items,
    evaluate,
    exact_mcnemar_power,
    load_jsonl,
    minimum_detectable,
    required_items,
    train_text,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kgirl.temper")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gate", help="may the tuned model replace its base? ACCEPT / REJECT / INCOMPLETE")
    g.add_argument("--eval", required=True)
    g.add_argument("--suite")
    g.add_argument("--train", nargs="*", default=None)
    g.add_argument("--no-training", action="store_true", help="the swap involved no fine-tuning (no leakage check)")
    g.add_argument("--shadow")
    g.add_argument("--artifact", help="sha of the served artifact (the GGUF Ollama will serve); required for ACCEPT")
    g.add_argument("--min-items", type=int, default=GateConfig.min_items)
    g.add_argument("--out")

    p = sub.add_parser("plan", help="exact-power paired sample size, or minimum detectable gain")
    p.add_argument("--delta", type=float)
    p.add_argument("--items", type=int)
    p.add_argument("--discordance", type=float, default=0.2)
    p.add_argument("--asymptotic", action="store_true", help="use Connor (1987) normal approximation instead of exact McNemar")

    s = sub.add_parser("suite", help="generate or verify the >=219-item Stage-2 held-out suite with independent oracles")
    s.add_argument("--out", help="write suite JSONL here (e.g. runs/temper/stage2_suite.jsonl)")
    s.add_argument("--include-oracle", action="store_true", help="include executable oracle metadata in JSONL rows")
    s.add_argument("--train", nargs="*", default=None, help="optional SFT JSONL files to check for shingle leakage")
    s.add_argument("--verify", action="store_true", help="run self-integrity, oracle, and leakage checks")
    s.add_argument("--seed", type=float, default=0.4123)

    r = sub.add_parser("run", help="serve a backend on the 240-item Stage-2 suite; emit gate rows")
    r.add_argument("--backend", required=True, help="ollama:<model> or tauls:<active_dir>")
    r.add_argument("--arm", required=True, choices=["base", "tuned"])
    r.add_argument("--artifact", help="sha256 of the served artifact (auto-detected when omitted)")
    r.add_argument("--temps", nargs="*", type=float, default=None)
    r.add_argument("--seeds", nargs="*", type=float, default=None)
    r.add_argument("--suite-seed", type=float, default=0.4123)
    r.add_argument("--device", default="auto", help="tauls backend device (cpu while the GPU is busy)")
    r.add_argument("--limit", type=int, default=0, help="first N items only — a smoke, NOT a valid gate run")
    r.add_argument("--out", required=True)

    sh = sub.add_parser("shadow", help="run both arms on unscored goals; emit G4 shadow rows")
    sh.add_argument("--base", required=True)
    sh.add_argument("--tuned", required=True)
    sh.add_argument("--goals", required=True, help="JSONL rows {item, text}")
    sh.add_argument("--temperature", type=float, default=0.5)
    sh.add_argument("--device", default="auto")
    sh.add_argument("--out", required=True)

    a = ap.parse_args(argv)

    if a.cmd == "plan":
        if (a.delta is None) == (a.items is None):
            ap.error("plan needs exactly one of --delta or --items")
        exact = not a.asymptotic
        mode = "exact McNemar" if exact else "Connor asymptotic"
        if a.delta is not None:
            n = required_items(a.delta, a.discordance, exact=exact)
            pw = exact_mcnemar_power(n, a.delta, a.discordance)
            asym = connor_items(a.delta, a.discordance)
            print(f"{n} paired items detect a {a.delta:.3f} gain "
                  f"(discordance {a.discordance}, α 0.05 one-sided, 80 % power, {mode}; exact power={pw:.3f}, Connor={asym})")
        else:
            md = minimum_detectable(a.items, a.discordance, exact=exact)
            print(f"{a.items} paired items detect a gain of {md:.3f} "
                  f"(discordance {a.discordance}, α 0.05 one-sided, 80 % power, {mode})")
        return 0

    if a.cmd == "suite":
        from .suite import build_stage2_suite, verify_suite_integrity, write_stage2_jsonl
        items = build_stage2_suite(seed=a.seed)
        train_rows = [train_text(r) for f in (a.train or []) for r in load_jsonl(f)]
        rep = verify_suite_integrity(items, train_rows)
        if a.out:
            write_stage2_jsonl(a.out, seed=a.seed, include_oracle=a.include_oracle)
        print(json.dumps(rep, indent=2))
        return 0 if rep["ok"] else 1

    if a.cmd == "run":
        from .run import TEMPS, SEEDS, artifact_sha, make_backend, ollama_artifact_sha, run_suite
        backend = make_backend(a.backend, device=a.device)
        artifact = a.artifact
        if artifact is None:
            if a.backend.startswith("tauls:"):
                d = Path(a.backend[len("tauls:"):]).expanduser().resolve()
                ck = d / "inference.pt" if (d / "inference.pt").exists() else d / "model.pt"
                artifact = artifact_sha(ck) if ck.is_file() else None
            elif a.backend.startswith("ollama:"):
                artifact = ollama_artifact_sha(a.backend[len("ollama:"):])
        if artifact is None:
            ap.error("could not determine the served artifact sha; pass --artifact")
        rows = run_suite(backend, arm=a.arm, artifact=artifact,
                         temps=tuple(a.temps) if a.temps else TEMPS,
                         seeds=tuple(a.seeds) if a.seeds else SEEDS,
                         suite_seed=a.suite_seed, limit=a.limit, log=lambda m: print(m, flush=True))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        ok = sum(x["success"] for x in rows)
        print(f"{len(rows)} rows ({a.arm}), success {ok}/{len(rows)} -> {a.out}")
        if a.limit:
            print("WARNING: --limit run is a smoke, not a valid gate evaluation")
        return 0

    if a.cmd == "shadow":
        from .run import make_backend, run_shadow
        goals = load_jsonl(a.goals)
        rows = run_shadow(make_backend(a.base, device=a.device), make_backend(a.tuned, device=a.device),
                          goals, temperature=a.temperature)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        print(f"{len(rows)} shadow rows -> {a.out}")
        return 0

    suite = {str(r["item"]): r.get("text", "") for r in load_jsonl(a.suite)} if a.suite else None
    train = [train_text(r) for f in a.train for r in load_jsonl(f)] if a.train else None
    shadow = load_jsonl(a.shadow) if a.shadow else None
    rep = evaluate(load_jsonl(a.eval), GateConfig(min_items=a.min_items), a.artifact, suite, train,
                   trained=not a.no_training, shadow=shadow)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(f"verdict: {rep['verdict']}")
    for name, gate in rep["gates"].items():
        state = {True: "pass", False: "FAIL", None: "missing"}[gate["pass"]]
        detail = "; ".join(gate.get("problems", [])) or ", ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in gate.items()
            if k in ("delta", "lower_bound", "p", "method", "rho", "worst_family", "worst_delta", "paired_items"))
        print(f"  {name} {state:<7} {detail}")
    return {"ACCEPT": 0, "REJECT": 1, "INCOMPLETE": 2}[rep["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
