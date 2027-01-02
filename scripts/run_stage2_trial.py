"""Stage-2 specialist swap trial — run ONLY when the GPU is free (8 GB card, no stacking).

Base arm: Ollama model (default qwen2.5-coder:7b).
Tuned arm: standalone `tauls:<dir>` or tiered `tauls-jev:<dir>+<base_model>` (`--mode tiered-jev` default,
or `--mode standalone` for pure 16M on all 6 families including `smith_repair`).
Shadow traffic (G4): 24 deterministic unscored Jev workspace decision states compared on canonical
parsed decisions (`OP [target]`) at temperature=0.1 (`temper.gate` G4 spec: parsed decision drift <= 0.25).
Leakage (G0): checked against BOTH the indexed multi-repo pretraining corpus AND `stage2_sft.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def atlas_roots() -> list[str]:
    db = sqlite3.connect(f"file:{Path.home() / '.kgirl' / 'atlas.db'}?mode=ro", uri=True)
    try:
        return [r[0] for r in db.execute("SELECT root FROM repos") if Path(r[0]).is_dir()]
    finally:
        db.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", default=str(ROOT / "runs" / "tauls" / "stage2"))
    ap.add_argument("--base-model", default="qwen2.5-coder:7b")
    ap.add_argument("--tuned-device", default="cuda")
    ap.add_argument("--mode", choices=("standalone", "tiered-jev"), default="tiered-jev",
                    help="standalone: pure 16M TA-ULS on all 6 families; tiered-jev: TA-ULS on Jev ops + base Smith on repair")
    a = ap.parse_args()
    work = Path(a.work).expanduser()
    manifest = json.loads((work / "artifacts" / "manifest.json").read_text(encoding="utf-8"))
    art_dir = manifest["tuned_artifact_dir"]
    art_sha = manifest["tuned_artifact_sha256"]

    from kgirl.tauls.data import iter_documents
    from kgirl.temper.gate import GateConfig, evaluate, load_jsonl, train_text
    from kgirl.temper.run import build_jev_shadow_goals, make_backend, run_shadow, run_suite
    from kgirl.temper.suite import build_stage2_suite, write_stage2_jsonl

    t0 = time.time()
    write_stage2_jsonl(work / "suite.jsonl")
    items = build_stage2_suite()
    suite = {it.item: it.text for it in items}

    train = [" ".join([d.framed()]) for d in iter_documents(atlas_roots())]
    sft_path = work / "stage2_sft.jsonl"
    if sft_path.is_file():
        train.extend(train_text(r) for r in load_jsonl(str(sft_path)))
    (work / "train_corpus.jsonl").write_text(
        "".join(json.dumps({"prompt": t}) + "\n" for t in train), encoding="utf-8")

    base = make_backend(f"ollama:{a.base_model}")
    tuned_spec = f"tauls:{art_dir}" if a.mode == "standalone" else f"tauls-jev:{art_dir}+{a.base_model}"
    tuned = make_backend(tuned_spec, device=a.tuned_device)

    rows_base = run_suite(base, arm="base", artifact=manifest.get("base_artifact_sha") or a.base_model,
                          log=lambda m: print("base:", m, flush=True))
    (work / "rows_base.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_base), encoding="utf-8")
    rows_tuned = run_suite(tuned, arm="tuned", artifact=art_sha,
                           log=lambda m: print("tuned:", m, flush=True))
    (work / "rows_tuned.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_tuned), encoding="utf-8")

    goals = build_jev_shadow_goals(count=24)
    (work / "shadow_goals.jsonl").write_text("".join(json.dumps(g) + "\n" for g in goals), encoding="utf-8")
    shadow = run_shadow(base, tuned, goals, temperature=0.1, canonicalize=True)
    (work / "shadow.jsonl").write_text("".join(json.dumps(s) + "\n" for s in shadow), encoding="utf-8")

    rep = evaluate(rows_base + rows_tuned, GateConfig(), art_sha, suite, train,
                   trained=True, shadow=shadow)
    rep["trial"] = {
        "base_model": a.base_model,
        "mode": a.mode,
        "tuned_artifact_sha256": art_sha,
        "shadow_n": len(shadow),
        "shadow_source": "24 deterministic unscored Jev workspace decision states (canonical parsed ops)",
        "wall_s": round(time.time() - t0, 1),
    }
    (work / "gate_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"verdict: {rep['verdict']}")
    for name, gate in rep["gates"].items():
        print(f"  {name}: {gate['pass']}")
    return {"ACCEPT": 0, "REJECT": 1, "INCOMPLETE": 2}[rep["verdict"]]


if __name__ == "__main__":
    raise SystemExit(main())
