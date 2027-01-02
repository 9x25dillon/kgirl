"""CLI entry point: ``python3 -m kgirl.fboy [--out path] [--sobinlex]``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .addressing import Address
from .basin import KVCache, ToyFboyLM
from .local_runtime import collect_local_stack_status
from .self_model import ObservationOperatorP, SelfModel
from .signatures import run_fboy_suite
from .sobinlex_catalog import build_sobinlex_integration_report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kgirl-fboy")
    ap.add_argument("--out", default="", help="Optional path to write sealed JSON report")
    ap.add_argument(
        "--sobinlex",
        action="store_true",
        help="Include SoBinLex-AI (gods-eye-view) honest-provenance & surface snapshot",
    )
    ap.add_argument(
        "--live",
        action="store_true",
        help="Print live host/Ollama/services/working-form status and exit (no toy run)",
    )
    args = ap.parse_args(argv)
    if args.live:
        rep = collect_local_stack_status()
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0
    rep = run_fboy_suite(out_path=None)
    if args.sobinlex:
        model = ToyFboyLM()
        kv = KVCache(model.cfg.n_layers)
        sm = SelfModel(ObservationOperatorP(dim_in=16, dim_subspace=4))
        rep["sobinlex_integration"] = build_sobinlex_integration_report(
            model=model,
            address=Address.corner(0),
            self_model=sm,
            kv_cache=kv,
        )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
