"""`python -m kgirl.camp [drill ...] [--json]`. Exit code 0 when every chosen drill ran, whatever its verdict."""

from __future__ import annotations

import argparse
import json

from .drills import DRILLS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kgirl.camp", description=__doc__)
    ap.add_argument(
        "drill", nargs="*", help=f"any of: {', '.join(DRILLS)} (default: all)"
    )
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    unknown = [d for d in a.drill if d not in DRILLS]
    if unknown:
        ap.error(f"unknown drill: {', '.join(unknown)}")
    out = []
    for name in a.drill or DRILLS:
        r = DRILLS[name]()
        out.append(r.to_dict())
        if not a.json:
            print(f"{'PASS' if r.passed else 'FAIL'}  {name}: {r.question}", flush=True)
            for k, v in r.measured.items():
                print(f"        {k}: {v}", flush=True)
    if a.json:
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
