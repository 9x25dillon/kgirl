"""Launcher: kgirl-flotensuation — the retro-RGB dual-mind console."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kgirl-flotensuation")
    ap.add_argument("--dir", help="project directory kgirl may read and (with approval) change")
    ap.add_argument("--no-workspace", action="store_true")
    ap.add_argument("--no-desktop", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--wallpapers", default=str(Path.home() / "fLOTENSUATION" / "assets" / "wallpapers"))
    ap.add_argument("--captures", default=str(Path.home() / "fLOTENSUATION" / "enshitification"))
    ap.add_argument("--assets", default=str(Path.home() / "fLOTENSUATION" / "assets"))
    ap.add_argument("--no-dual", action="store_true", help="skip dual-mind polling")
    ap.add_argument("--beginner", action="store_true", help="start with hover help on")
    args = ap.parse_args(argv)

    from . import available, INSTALL_HINT
    if not available():
        print(INSTALL_HINT, file=sys.stderr)
        return 2
    os.environ.setdefault("COLORTERM", "truecolor")

    from kgirl.harness.cli import _assistant
    from kgirl.harness.ui import workspace_root
    from kgirl.harness.ui.backend import HarnessBackend
    from .app import Flotensuation
    from .dual_source import DualSource

    ns = argparse.Namespace(home=getattr(args, "home", None), keep=False)
    assistant = _assistant(ns)
    backend = HarnessBackend(assistant, workspace_root=workspace_root(args),
                             auto_edit=bool(args.yes), enable_desktop=not args.no_desktop)
    dual = None if args.no_dual else DualSource()
    try:
        Flotensuation(backend, dual=dual, wallpapers=Path(args.wallpapers),
                      captures=Path(args.captures), assets=Path(args.assets),
                      beginner=args.beginner).run()
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
