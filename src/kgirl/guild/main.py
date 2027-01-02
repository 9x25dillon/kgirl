from __future__ import annotations
import argparse, json, os
from .mode import current_mode
from .identity import mint_session_id
from .review import process_ancestry, review_allowed
from ..hardware import inspect_edge_hardware

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kgirl.guild")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("status", "profile", "train", "gate", "rollback", "review"):
        p = sub.add_parser(name); p.add_argument("--dry-run", action="store_true")
    sub.choices["train"].add_argument("--sid")
    sub.choices["gate"].add_argument("--expert-id")
    a = ap.parse_args(argv)
    home = os.environ.get("KGIRL_HOME", "~/.kgirl")
    if a.command == "status":
        payload = {"mode": current_mode(home).value, "home": os.path.expanduser(home),
                   "hardware": inspect_edge_hardware(home)}
        print(json.dumps(payload, sort_keys=True)); return 0
    if a.command == "profile":
        print(json.dumps({"mode": current_mode(home).value, "status": "record-only until labeled evidence exists"},
                         sort_keys=True)); return 0
    if a.command == "train":
        sid = a.sid or mint_session_id()
        print(json.dumps({"sid": sid, "status": "staged", "dry_run": bool(a.dry_run)})); return 0
    if a.command == "gate":
        print(json.dumps({"expert_id": a.expert_id, "promotion": "refused_without_grade_a",
                          "dry_run": bool(a.dry_run)})); return 0
    if a.command == "review":
        if not review_allowed(is_tty=os.isatty(0), ancestry=process_ancestry(os.getppid())):
            print("review requires a human interactive process", flush=True)
            return 2
        print("review is human-only"); return 0
    print(json.dumps({"command": a.command, "status": "guarded", "dry_run": bool(a.dry_run)})); return 0
