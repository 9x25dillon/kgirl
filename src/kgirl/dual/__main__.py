from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kgirl.harness.llm.base import Message

from . import mesh_bridge, vram
from .config import DualConfig
from .judge import JudgeServer
from .ledger import DualLedger
from .mind_a import MindA


def _status() -> dict[str, Any]:
    cfg = DualConfig.load()
    out: dict[str, Any] = {"config": cfg.to_dict()}
    try:
        ledger = DualLedger(cfg.ledger_path)
        out["ledger"] = {"head": ledger.head(), "verify": ledger.verify()}
    except Exception as exc:
        out["ledger"] = {"error": str(exc)}
    try:
        out["mind_a"] = MindA(cfg).status()
    except Exception as exc:
        out["mind_a"] = {"error": str(exc)}
    try:
        pinned = cfg.mind_a_dir / "mesh" / "manifest.json"
        out["mesh"] = {
            "pinned": pinned.is_file(),
            "council": mesh_bridge.council_health(cfg.council_port),
        }
    except Exception as exc:
        out["mesh"] = {"error": str(exc)}
    try:
        snap = vram.snapshot()
        out["vram"] = {
            **snap,
            "judge_profile": vram.judge_profile(
                snap, min_free_mib=cfg.judge_gpu_min_free_mib, alert_c=cfg.thermal_alert_c
            ),
            "recommended_coder": vram.pick_coder(snap),
        }
    except Exception as exc:
        out["vram"] = {"error": str(exc)}
    try:
        out["services"] = vram.service_ports()
    except Exception as exc:
        out["services"] = {"error": str(exc)}
    return out


def main(argv: list[str] | None = None) -> int:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["expert"]:
        from . import expert
        cfg = DualConfig.load()
        return expert.main(cfg, DualLedger(cfg.ledger_path), argv[1:])
    ap = argparse.ArgumentParser(prog="kgirl-dual")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("expert", help="The 1.5B coding expert: nightly training, exam, and live adapter swapping")
    sub.add_parser("status", help="Config, ledger head, Mind A state, mesh/council, VRAM budget, service ports")
    p_evolve = sub.add_parser("evolve", help="Run one Mind A evolution cycle (SFT -> distill -> morph -> quantize -> promote)")
    p_evolve.add_argument(
        "--sft", nargs="*", default=[], help="SFT JSONL paths; defaults to the collected dual-channel artifact"
    )
    p_evolve.add_argument("--roots", nargs="*", default=[], help="Code roots for corpus/SFT rebuild")
    p_evolve.add_argument("--preset", default="small", help="TA-ULS preset for bootstrap (tiny|small|desk-8gb)")
    p_evolve.add_argument("--device", default="auto")
    p_evolve.add_argument("--dry-run", action="store_true")
    p_judge = sub.add_parser("judge", help="On-demand Qwen4-35B-A3B judge server (soak-cleared Vulkan profile)")
    judge_sub = p_judge.add_subparsers(dest="judge_cmd", required=True)
    p_jstart = judge_sub.add_parser("start", help="Start the judge (auto gpu/cpu arbitration)")
    p_jstart.add_argument("--profile", default="auto", choices=["auto", "gpu", "cpu"])
    p_jstart.add_argument("--wait-s", type=float, default=240.0)
    judge_sub.add_parser("stop", help="Stop the judge started by this lane (pidfile only)")
    judge_sub.add_parser("health", help="Judge /health probe")
    p_judge_smoke = judge_sub.add_parser("smoke", help="Start if needed, run prompts, report tok/s, then stop")
    p_judge_smoke.add_argument("--prompts", type=int, default=3)
    p_judge_smoke.add_argument("--keep", action="store_true", help="Leave the judge running after smoke")
    p_auto = sub.add_parser("autopilot", help="Mind B supervised cycle: collect → leak screen → evolve → TEMPER → judge → keep/rollback")
    p_auto.add_argument("--sft", nargs="*", default=[], help="Harness SFT JSONL sources")
    p_auto.add_argument("--teach-results", default="", help="kgirl-teach results JSONL (judge re-verified)")
    p_auto.add_argument("--roots", nargs="*", default=[], help="Code roots for the training corpus")
    p_auto.add_argument("--preset", default="small")
    p_auto.add_argument("--device", default="auto")
    p_auto.add_argument("--dry-run", action="store_true")
    p_auto.add_argument("--limit", type=int, default=0, help="TEMPER suite item limit (0 = full 240)")
    p_auto.add_argument("--judge", default="auto", choices=["auto", "off"])
    p_auto.add_argument("--ctx", type=int, default=0, help="Override model context for small corpora")
    p_auto.add_argument("--val-permille", type=int, default=0, help="Override validation split for small corpora")
    p_src = sub.add_parser("sources", help="Build the verified training sources the autopilot channel reads "
                                           "(practice tasks + accepted journal edits) under ~/.kgirl/dual/sources")
    p_src.add_argument("--practice", type=int, default=3500, help="Practice rows (0 = none)")
    p_src.add_argument("--seed", type=float, default=0.2718, help="Practice seed (never the suite's 0.4123)")
    p_src.add_argument("--no-journal", action="store_true", help="Leave out accepted edits from the undo journal")
    p_lora = sub.add_parser("lora", help="LoRA coder lane: train, convert, adapter bank")
    lora_sub = p_lora.add_subparsers(dest="lora_cmd", required=True)
    p_ltrain = lora_sub.add_parser("train", help="Train a LoRA adapter (qlora venv, VRAM-gated)")
    p_ltrain.add_argument("--data", required=True, help="JSONL rows {prompt, completion}")
    p_ltrain.add_argument("--steps", type=int, default=200)
    p_ltrain.add_argument("--seed", type=float, default=0.4123)
    p_ltrain.add_argument("--name", default="", help="Adapter output directory name")
    p_ltrain.add_argument("--bs", type=int, default=2)
    p_ltrain.add_argument("--accum", type=int, default=4)
    p_ltrain.add_argument("--seq", type=int, default=256)
    p_ltrain.add_argument("--fp32", action="store_true", help="Pure fp32 compute for 8 GB cards")
    p_ltrain.add_argument("--min-free", type=float, default=6800.0, help="VRAM gate threshold in MiB")
    lora_sub.add_parser("convert-base", help="Convert the HF coder base to GGUF f16")
    p_lconv = lora_sub.add_parser("convert-adapter", help="Convert a trained adapter to GGUF LoRA")
    p_lconv.add_argument("--dir", required=True, help="Adapter directory (peft final/)")
    p_coder = sub.add_parser("coder", help="LoRA coder server on :8093")
    coder_sub = p_coder.add_subparsers(dest="coder_cmd", required=True)
    p_cstart = coder_sub.add_parser("start")
    p_cstart.add_argument("--lora", default="", help="GGUF LoRA path to load at startup")
    coder_sub.add_parser("stop")
    coder_sub.add_parser("health")
    p_mesh = sub.add_parser("mesh", help="Hash-pinned tauls_qwen4 mesh bridge and council server")
    mesh_sub = p_mesh.add_subparsers(dest="mesh_cmd", required=True)
    mesh_sub.add_parser("pin", help="Copy + SHA-verify the trained mesh into ~/.kgirl/dual/mind_a/mesh")
    mesh_sub.add_parser("health", help="Council /health probe")
    mesh_sub.add_parser("start", help="Start council_v2 on the pinned mesh")
    mesh_sub.add_parser("stop", help="Stop the council started by this bridge (pidfile only)")
    args = ap.parse_args(argv)
    if args.cmd == "status":
        print(json.dumps(_status(), indent=2, sort_keys=True, default=str))
        return 0
    cfg = DualConfig.load()
    ledger = DualLedger(cfg.ledger_path)
    if args.cmd == "evolve":
        report = MindA(cfg, ledger).evolve(
            args.sft, roots=args.roots, preset=args.preset, dry_run=args.dry_run, device=args.device
        )
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True, default=str))
        return 0
    if args.cmd == "mesh":
        if args.mesh_cmd == "pin":
            result = mesh_bridge.pin_mesh(cfg, ledger)
        elif args.mesh_cmd == "health":
            result = mesh_bridge.council_health(cfg.council_port)
        elif args.mesh_cmd == "start":
            result = mesh_bridge.start_council(cfg, ledger)
        else:
            result = mesh_bridge.stop_council(cfg, ledger)
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0 if result.get("ok") else 1
    if args.cmd == "autopilot":
        import sys
        from .autopilot import run_cycle
        overrides: dict[str, Any] = {}
        if args.ctx:
            overrides["model_set"] = {"ctx": args.ctx}
        if args.val_permille:
            overrides["val_permille"] = args.val_permille
        result = run_cycle(cfg, ledger=ledger, sft_sources=tuple(args.sft),
                           teach_results=args.teach_results or None, roots=tuple(args.roots), preset=args.preset,
                           device=args.device, dry_run=args.dry_run, limit=args.limit, judge_mode=args.judge,
                           evolve_overrides=overrides or None,
                           log=lambda *a, **k: print(*a, file=sys.stderr, **k))
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0 if result.get("status") in ("promoted", "provisional", "proposal", "held") else 1
    if args.cmd == "sources":
        import os
        from . import journal_edits, practice
        out = cfg.home / "sources"
        report: dict[str, Any] = {}
        if args.practice > 0:
            report["practice"] = practice.write(out / "practice.jsonl", args.practice, seed=args.seed)
        else:
            (out / "practice.jsonl").unlink(missing_ok=True)
        journal = Path(os.environ.get("KGIRL_HOME", str(Path.home() / ".kgirl"))) / "agent_service" / "journal.db"
        if args.no_journal:
            (out / "journal.jsonl").unlink(missing_ok=True)
        elif journal.is_file():
            report["journal"] = journal_edits.write(journal, out / "journal.jsonl")
        ledger.record("sources_built", {k: {kk: vv for kk, vv in v.items() if kk != "path"} for k, v in report.items()})
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    if args.cmd == "lora":
        from . import lora_train
        if args.lora_cmd == "train":
            result = lora_train.train(cfg, args.data, ledger=ledger, steps=args.steps, seed=args.seed,
                                      out_name=args.name or None, bs=args.bs, accum=args.accum,
                                      seq=args.seq, fp32=args.fp32, min_free_mib=args.min_free)
        elif args.lora_cmd == "convert-base":
            result = lora_train.convert_base(cfg)
        else:
            result = lora_train.convert_adapter(cfg, args.dir)
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0 if result.get("ok") else 1
    if args.cmd == "coder":
        from .coder_server import CoderServer
        server = CoderServer(cfg, ledger)
        if args.coder_cmd == "start":
            result = server.start(lora=Path(args.lora) if args.lora else None)
        elif args.coder_cmd == "stop":
            result = server.stop()
        else:
            result = server.health()
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0 if result.get("ok") else 1
    if args.cmd == "judge":
        server = JudgeServer(cfg, ledger)
        if args.judge_cmd == "start":
            result = server.start(profile=args.profile, wait_s=args.wait_s)
        elif args.judge_cmd == "stop":
            result = server.stop()
        elif args.judge_cmd == "health":
            from .judge import health
            result = health(cfg)
        else:
            result = _judge_smoke(server, args.prompts, keep=args.keep)
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
        return 0 if result.get("ok") else 1
    return 1


def _judge_smoke(server: JudgeServer, prompts: int, *, keep: bool = False) -> dict[str, Any]:
    import time

    started = server.start()
    if not started.get("ok"):
        return started
    backend = server.backend()
    questions = [
        "Reply with exactly: JUDGE ONLINE",
        "What is 17 * 23? Answer with the number only.",
        "Write a one-line Python lambda that doubles its input.",
    ][: max(1, prompts)]
    rows = []
    try:
        for q in questions:
            t0 = time.perf_counter()
            out = backend.complete("You are a precise judge. Answer briefly.", [Message("user", q)],
                                   max_tokens=96, temperature=0.0)
            elapsed = time.perf_counter() - t0
            rows.append({
                "prompt": q,
                "reply": out.text.strip()[:200],
                "output_tokens": out.output_tokens,
                "elapsed_s": round(elapsed, 2),
                "tok_per_s": round(out.output_tokens / elapsed, 2) if elapsed > 0 else None,
            })
    finally:
        if not keep:
            server.stop()
    return {"ok": True, "started": started, "rows": rows, "kept": keep}


if __name__ == "__main__":
    raise SystemExit(main())
