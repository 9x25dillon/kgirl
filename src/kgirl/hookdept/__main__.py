"""`python -m kgirl.hookdept "block force pushes" --block "git push --force" --allow "git push"`"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .core import SCHEMA, HookError, check, install_snippet, render, save, validate, write_hook


def _writer(kind: str, weights: str | None):
    """(ask function, list that collects the model names that answered)."""
    from kgirl.harness.llm import Message
    used: list[str] = []
    if kind == "tauls":
        from kgirl.harness.llm import TAULSBackend, WeightRegistry
        mind_a = Path(os.environ.get("KGIRL_HOME") or Path.home() / ".kgirl") / "dual/mind_a/lifecycle/active"
        path = mind_a if not weights and mind_a.exists() else WeightRegistry().resolve_tauls_path(weights)
        if path is None:
            raise HookError("no TA-ULS weights found; train some, pass --weights, or use --writer kgirl")
        backend = TAULSBackend(path)
        if not backend.available():
            raise HookError(f"TA-ULS weights at {path} cannot be loaded (is torch installed?)")

        def call(system, prompt, temp):
            return backend.complete(system, [Message("user", prompt)], max_tokens=700, temperature=temp)
    else:
        from kgirl.harness.hermes.router import Router
        router = Router.from_env()

        def call(system, prompt, temp):
            return router.complete("build", system, [Message("user", prompt)], max_tokens=1200, temperature=temp,
                                   format=SCHEMA)

    def ask(system: str, prompt: str, temp: float) -> str:
        done = call(system, prompt, temp)
        used.append(f"{done.backend}:{done.model}")
        return done.text
    return ask, used


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kgirl.hookdept", description="Write a tested agent hook from a sentence.")
    ap.add_argument("request", nargs="?", help="what the hook should do, in plain words")
    ap.add_argument("--writer", choices=["kgirl", "tauls"], default="kgirl", help="which model writes the spec")
    ap.add_argument("--weights", help="TA-ULS weights to use (default: the active generation)")
    ap.add_argument("--spec", type=Path, help="use a JSON spec file instead of a model")
    ap.add_argument("--field", choices=["command", "path", "content"], default="command",
                    help="what the --block, --warn and --allow texts are")
    for kind in ("block", "warn", "allow"):
        ap.add_argument(f"--{kind}", action="append", default=[], metavar="TEXT", help=f"text the hook must {kind}")
    ap.add_argument("--out", type=Path, help="folder to save the script in (default: only print it)")
    args = ap.parse_args(argv)
    mine = [{"field": args.field, "text": t, "expect": kind} for kind in ("block", "warn", "allow")
            for t in getattr(args, kind)]
    if bool(args.request) == bool(args.spec):
        ap.error("give either a request or --spec")
    if mine and not (args.allow and (args.block or args.warn)):
        ap.error("your own examples need at least one --allow and one --block or --warn")
    try:
        from ..access_rules import restricted_path
        for value in (args.spec, args.weights, args.out):
            if value and restricted_path(Path(value).expanduser()):
                raise HookError("protected hook path")
        if args.spec:
            raw = json.loads(args.spec.read_text(encoding="utf-8"))
            spec = validate({**raw, "examples": mine} if mine and isinstance(raw, dict) else raw)
            failures = check(spec)
            if failures:
                raise HookError("; ".join(failures))
            by = str(args.spec)
        else:
            ask, used = _writer(args.writer, args.weights)
            spec = write_hook(args.request, ask, mine)
            by = used[-1]
        path = save(spec, args.out) if args.out else None
    except (HookError, OSError, ValueError, RuntimeError) as exc:
        print(f"hookdept: {exc}", file=sys.stderr)
        return 1
    if path is None:
        print(render(spec))
    graded = "your examples" if mine else "the examples in the spec, which its author chose"
    print(f"{spec['name']} by {by}: passed {len(spec['examples'])} checks on {graded}.", file=sys.stderr)
    for rule in spec["rules"]:
        print(f"  {rule['action']} when {rule['field']} matches {rule['pattern']}", file=sys.stderr)
    if path:
        print(f"Saved {path}. It is not active. To use it, add this to your agent's hook settings:\n"
              + install_snippet(spec, path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
