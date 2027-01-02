#!/usr/bin/env python3
"""Export a secret-shielded, 100%-offline travel pack JSON for the Samsung kgirl-mobile APK.

Includes public-safe EFL v2.0 trajectories/invariants/dead-ends, the 4-layer subsystem
map, Atlas repository summaries, and active non-secret Soup fragments so the mobile app
can browse, search, and queue prompts completely offline (airplane mode / zero service).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def build_travel_pack(home: Path | None = None) -> dict:
    from kgirl.efl.trajectories import DEAD_ENDS, INVARIANTS, TRAJECTORIES
    from kgirl.efl.verify import run_all as efl_verify_all
    from kgirl.harness.assistant import Assistant
    from kgirl.harness.atlas.secrets import secret_reason
    from kgirl.harness.console.capabilities import REPO_ITEMS

    a = Assistant(home=home)
    try:
        repos = [
            {
                "name": r["name"],
                "nfiles": r.get("nfiles", 0),
                "nsymbols": r.get("nsymbols", 0),
            }
            for r in a.atlas.repos()
        ]
        safe_memories = []
        for frag in a.soup.all(status="active"):
            if secret_reason(f"soup/{frag.id}", frag.text):
                continue
            safe_memories.append(
                {
                    "id": frag.id,
                    "kind": frag.kind,
                    "scope": frag.scope,
                    "utility": round(frag.utility, 3),
                    "text": frag.text[:600],
                }
            )
    finally:
        a.close()

    efl_checks = efl_verify_all()
    return {
        "schema": "kgirl-travel-pack-v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "offline_capable": True,
        "efl": {
            "verified": sum(1 for r in efl_checks if r.passed),
            "total": len(efl_checks),
            "checks": [
                {"id": r.id, "claim": r.claim, "passed": r.passed, "detail": r.detail}
                for r in efl_checks
            ],
            "trajectories": [t.to_dict() for t in TRAJECTORIES],
            "invariants": list(INVARIANTS),
            "dead_ends": list(DEAD_ENDS),
        },
        "subsystems": [
            {
                "id": it["id"],
                "name": it["name"],
                "layer": it["layer"],
                "path": it["path"],
                "summary": it["summary"],
                "cli_hint": it.get("cli_hint", ""),
                "actions": [act["id"] for act in (it.get("actions") or [])],
            }
            for it in REPO_ITEMS
        ],
        "repos": repos,
        "memories": safe_memories[:200],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Export a secret-shielded offline travel pack for kgirl-mobile.")
    p.add_argument("-o", "--out", default="travel_pack.json", help="output JSON path")
    p.add_argument("--home", default=None, help="optional KGIRL_HOME override")
    args = p.parse_args(argv)

    pack = build_travel_pack(Path(args.home).expanduser() if args.home else None)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pack, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"wrote {out} ({out.stat().st_size} bytes): "
        f"EFL {pack['efl']['verified']}/{pack['efl']['total']}, "
        f"{len(pack['efl']['trajectories'])} trajectories, "
        f"{len(pack['subsystems'])} subsystems, "
        f"{len(pack['repos'])} repos, "
        f"{len(pack['memories'])} safe memories"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
