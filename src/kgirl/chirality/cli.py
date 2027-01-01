"""Small CLI for the reproducible harmonic stress path."""

from __future__ import annotations

import argparse
import json

from kgirl.evolve.chaos import ChaosRNG

from .harmonic import harmonic_roundtrip
from .ledger import ChiralityLedger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m kgirl.chirality")
    sub = parser.add_subparsers(dest="command", required=True)
    stress = sub.add_parser("stress")
    stress.add_argument(
        "--harmonic", default="200-300-2190", help="degree_out-compression-degree_in"
    )
    stress.add_argument(
        "--chaos-state",
        type=float,
        default=0.4123,
        help="initial state used to construct ChaosRNG; no other PRNG is used",
    )
    args = parser.parse_args(argv)
    if args.command == "stress":
        out_degree, level, in_degree = (int(part) for part in args.harmonic.split("-"))
        rng = ChaosRNG(args.chaos_state)
        ledger = ChiralityLedger()
        result = harmonic_roundtrip(
            in_degree, level, out_degree, rng=rng, ledger=ledger
        )
        print(
            json.dumps(
                {
                    "status": result.status,
                    "cost": result.cost.to_dict(),
                    "fidelity": result.fidelity.__dict__ if result.fidelity else None,
                    "ledger": {
                        "entries": [entry.to_dict() for entry in ledger.entries],
                        "verify": ledger.verify(),
                    },
                },
                default=lambda value: (
                    value.value if hasattr(value, "value") else str(value)
                ),
                sort_keys=True,
            )
        )
        return 0 if result.status == "ACCEPT" else 1
    return 2
