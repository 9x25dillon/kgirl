"""CLI for inspecting the local truth ledger without mediation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .disclosure import DisclosureKernel
from .evidence import EvidenceLevel
from .envelope import TruthEnvelope
from .negative import ChainIntegrityError, NegativeResultStore


def _path(value: str | None) -> Path:
    configured = value or os.environ.get("KGIRL_TRUTH_LEDGER")
    return (
        Path(configured).expanduser()
        if configured
        else Path.home() / ".kgirl" / "truth" / "ledger.jsonl"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="kgirl truth")
    parser.add_argument("--ledger", help="JSONL ledger path")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("verify")
    export = sub.add_parser("export")
    export.add_argument("--since-seq", type=int, default=1)
    audit = sub.add_parser("audit")
    audit.add_argument("action_id")
    force = sub.add_parser("force-disclose")
    force.add_argument("action_id")
    force.add_argument("--known", default="{}")
    args = parser.parse_args(argv)

    store = NegativeResultStore(_path(args.ledger))
    try:
        if args.command == "status":
            result = store.verify()
            result["fail_count"] = (
                store.fail_count() if result.get("ok", False) else None
            )
            print(json.dumps(result, sort_keys=True))
            return 0 if result.get("ok", False) else 2
        elif args.command == "verify":
            result = store.verify()
            print(json.dumps(result, sort_keys=True))
            return 0 if result.get("ok", False) else 2
        elif args.command == "export":
            print(
                json.dumps(
                    store.export(since_seq=args.since_seq), indent=2, sort_keys=True
                )
            )
        elif args.command == "audit":
            print(json.dumps(store.audit(args.action_id), indent=2, sort_keys=True))
        elif args.command == "force-disclose":
            known = json.loads(args.known)
            row = DisclosureKernel(store, TruthEnvelope()).force_disclose(
                action_id=args.action_id, known=known
            )
            print(json.dumps(row, sort_keys=True))
    except (ChainIntegrityError, ValueError, RuntimeError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        return 2
    return 0
