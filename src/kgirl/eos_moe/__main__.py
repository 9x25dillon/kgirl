"""CLI entrypoint for SEQUENCE-MoE (python -m kgirl.eos_moe)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from kgirl.evolve.chaos import ChaosRNG

from .corpus import build_expanded_corpus, write_corpus_artifacts
from .gates import run_gates
from .math_core import canon_bytes
from .prime_store import PrimeMatrixStore
from .router import RetrievalMoERouter


def cmd_build(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    artifacts = write_corpus_artifacts(out_dir, expand_count=args.expand, seed=args.seed)

    # Train Tier-A Retrieval-MoE router and stage it in the prime-addressed MatrixDB store
    records = build_expanded_corpus(target_count=args.expand, seed=args.seed)
    router = RetrievalMoERouter(records, seed=args.seed)
    train_summary = router.fit(steps=args.steps, base_lr=args.lr)
    embed_health = router.embedding_health()

    store_path = out_dir / "prime_store.db"
    if store_path.exists():
        store_path.unlink()
    rng = ChaosRNG(seed=args.seed)
    base_stub = {"base_anchor": np.asarray(rng.normal((16, 16)), dtype=np.float64)}
    with PrimeMatrixStore(store_path) as store:
        base_info = store.register_base_weights(base_stub)
        stage_info = store.stage_candidate(
            snapshot_id=f"tier-a-{args.expand}",
            params=router.parameters(),
            crt_address=151644,
            meta={
                "corpus_root_sha256": artifacts["expanded_root_sha256"],
                "train_accuracy": train_summary["train_accuracy"],
                "weights_sha256": train_summary["weights_sha256"],
            },
        )
        gate_report = None
        promoted = None
        if args.verify_gates:
            gate_report = run_gates(
                expand_count=args.expand,
                shadow_n=args.shadow_n,
                seed=args.seed,
                run_regression=not args.skip_regression,
            )
            gate_path = out_dir / "gate_report.json"
            gate_path.write_bytes(canon_bytes(gate_report) + b"\n")
            if args.promote and gate_report["verdict"] == "ACCEPT":
                promoted = store.promote(
                    snapshot_id=stage_info["snapshot_id"],
                    gate_verdict=gate_report["verdict"],
                    gate_sha256=gate_report["report_sha256"],
                )
        integrity = store.verify_integrity()

    summary = {
        "artifacts": artifacts,
        "router_train": train_summary,
        "embedding_health": embed_health,
        "prime_store": {
            "path": str(store_path),
            "base_bundle_sha256": base_info["bundle_sha256"],
            "staged_snapshot": stage_info["snapshot_id"],
            "staged_leaf_sha256": stage_info["leaf_sha256"],
            "crt_address": stage_info["crt_address"],
            "crt_residues": list(stage_info["crt_residues"]),
            "promoted": promoted,
            "integrity_ok": integrity["ok"],
        },
        "gate_verdict": gate_report["verdict"] if gate_report else "NOT_RUN",
        "gate_report_sha256": gate_report["report_sha256"] if gate_report else None,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if gate_report and gate_report["verdict"] != "ACCEPT":
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kgirl.eos_moe", description="SEQUENCE-MoE Tier A build & gate CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Emit sealed corpora, manifests, prime store, and optional gates")
    p_build.add_argument("--out", default="runs/eos-moe", help="Output directory (git-ignored runs/ by default)")
    p_build.add_argument("--expand", type=int, default=256, help="Total records in expanded dyadic corpus")
    p_build.add_argument("--seed", type=float, default=0.4123, help="ChaosRNG deterministic seed")
    p_build.add_argument("--steps", type=int, default=220, help="Tier-A router GD steps")
    p_build.add_argument("--lr", type=float, default=0.40, help="Tier-A router base learning rate")
    p_build.add_argument("--shadow-n", type=int, default=6, help="Held-out synthetic folds for G1 (>=6)")
    p_build.add_argument("--verify-gates", action="store_true", help="Run G0-G4 gate certification")
    p_build.add_argument("--skip-regression", action="store_true", help="Skip G4 external suites (unit testing only)")
    p_build.add_argument("--promote", action="store_true", help="Swap pointer inside prime_store.db if verdict==ACCEPT")
    p_build.set_defaults(func=cmd_build)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
