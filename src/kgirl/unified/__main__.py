"""`kgirl-unified` CLI: one command to inspect, connect, launch, and present the kgirl ecosystem."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .launch import launch, open_portal
from .portal import write_portal
from .registry import COMPONENTS, collection_dir, registry_dict
from .status import collect_status, format_status_text


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="kgirl-unified",
        description="Unified coordinator for kgirl programs, services, archives, and presentation portal.",
    )
    ap.add_argument(
        "--version", action="version", version=f"kgirl-unified {__version__}"
    )
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("control", help="Open any module, start or stop services, and change settings")
    sub.add_parser("voice", help="Talk to kgirl through local Voicebox")
    sub.add_parser("morph", help="Choose tools for the current task")
    sub.add_parser("hooks", help="Write or preview a hook without activating it")
    verify = sub.add_parser("verify", help="Check SHA-256 for a collection or staged bundle")
    verify.add_argument("directory", nargs="?", type=Path, default=collection_dir())
    sub.add_parser("up", help="Start everything: voice, coding service, Studio and the companion")
    sub.add_parser("down", help="Stop what `up` started")
    sub.add_parser("models", help="See the models, memory and training, or switch: models use NAME")
    sub.add_parser("expert", help="The coding expert: status, night, use NAME")
    sub.add_parser("proposals", help="Drafted changes to hooks, instructions and settings, for you to approve")
    release = sub.add_parser("release", help="Stage a local source release from a trusted checkout")
    release.add_argument("--arch", action="store_true", help="Build locally with makepkg and inspect with namcap")

    p_st = sub.add_parser(
        "status",
        help="Show live status across services, launchers, manifest, and backup drives",
    )
    p_st.add_argument("--json", action="store_true")

    p_ls = sub.add_parser("list", help="List all registered kgirl components")
    p_ls.add_argument("--json", action="store_true")
    p_ls.add_argument("--category", default="")

    p_pt = sub.add_parser(
        "portal",
        help="Generate (and optionally open) the offline Presentation Portal HTML",
    )
    p_pt.add_argument(
        "--out",
        default="",
        help="Output HTML path outside sealed collections (default: user state directory)",
    )
    p_pt.add_argument(
        "--no-open",
        action="store_true",
        help="Write the HTML without launching a browser",
    )

    for name, desc in (
        ("studio", "Open the unified Nexus Studio web UI (:8770)"),
        ("flotensuation", "Launch the FLoTENSUATION retro-RGB dual-mind TUI"),
        ("tui", "Launch the kgirl terminal UI"),
        ("second", "Launch the optional local-only desktop companion"),
        ("doctor", "Run kgirl doctor health diagnostics"),
        ("dual", "Run kgirl-dual subcommands (default: status)"),
        ("pocket", "Run kgirl-pocket subcommands (default: status)"),
        ("watch", "Run kgirl-watch subcommands (default: log)"),
        ("vault", "Run kgirl-vault subcommands (default: status)"),
    ):
        p = sub.add_parser(name, help=desc)
        p.add_argument("args", nargs=argparse.REMAINDER)

    return ap


def _load_manifest() -> dict | None:
    mpath = collection_dir() / "MANIFEST.json"
    if not mpath.is_file():
        return None
    try:
        return json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["morph"]:
        from kgirl.morph.__main__ import main as morph_main
        return morph_main(argv[1:])
    if argv[:1] == ["hooks"]:
        from kgirl.hookdept.__main__ import main as hook_main
        return hook_main(argv[1:])
    from ..access_rules import command_denial
    denial = command_denial(argv, Path.cwd())
    if denial:
        print(f"Request refused: {denial}", file=sys.stderr)
        return 1
    if argv[:1] == ["models"] and argv[1:2] not in (["-h"], ["--help"]):
        from .models import main as models_main
        return models_main(argv[1:])
    if argv[:1] == ["proposals"]:
        from .proposals import main as proposals_main
        return proposals_main(argv[1:])
    if argv[:1] == ["expert"]:
        from ..dual.__main__ import main as dual_main
        return dual_main(argv)
    if argv[:1] in (["up"], ["down"]):
        from .everything import main as everything_main
        return everything_main(argv)
    if argv[:1] == ["voice"]:
        from .voice import main as voice_main
        return voice_main(argv[1:])
    if argv[:1] == ["control"]:
        from kgirl.control.__main__ import main as control_main
        return control_main(argv[1:])
    args = ap.parse_args(argv)
    cmd = args.cmd or "status"

    if cmd == "verify":
        from .verification import verify_collection
        result = verify_collection(args.directory.expanduser())
        print(result)
        return 0 if result == "VERIFIED" else 1
    if cmd == "release":
        from .release import stage
        try:
            stage(arch=args.arch)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Cannot stage release: {exc}", file=sys.stderr)
            return 1
        return 0
    if cmd == "status":
        snap = collect_status()
        print(
            json.dumps(snap, indent=2)
            if getattr(args, "json", False)
            else format_status_text(snap)
        )
        return 0
    if cmd == "list":
        if getattr(args, "json", False):
            print(json.dumps(registry_dict(_load_manifest()), indent=2))
            return 0
        cat = getattr(args, "category", "")
        for c in COMPONENTS:
            if cat and c.category != cat:
                continue
            port = f":{c.port}" if c.port else ""
            print(
                f"  [{c.classification:<12s}] {c.id:<14s} {c.category:<10s} {c.name}{port}"
            )
        return 0
    if cmd == "portal":
        out = Path(args.out).expanduser() if args.out else None
        try:
            html_path = write_portal(out)
        except (OSError, ValueError) as exc:
            print(f"Cannot write portal: {exc}", file=sys.stderr)
            return 1
        print(f"wrote presentation portal: {html_path}")
        if not args.no_open:
            open_portal(html_path)
        return 0
    try:
        extra = [a for a in getattr(args, "args", []) if a != "--"]
        return launch(cmd, extra)
    except (FileNotFoundError, PermissionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
