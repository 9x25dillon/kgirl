"""`python -m kgirl.control`: see and change what kgirl runs and what it is allowed to do."""

from __future__ import annotations

import argparse
import json
import sys

from . import core


def _agreed(question: str, yes: bool) -> bool:
    if yes:
        return True
    if not sys.stdin.isatty():
        print(f"{question} Nothing changed. Add --yes to confirm.", file=sys.stderr)
        return False
    return input(f"{question} Continue? [y/N] ").strip().lower() in ("y", "yes")


def _status(as_json: bool) -> int:
    settings, modules = core.describe(), core.modules()
    services = {name: core.service_state(name) for name in core.SERVICES}
    if as_json:
        print(json.dumps({"settings": {n: {"value": v, "source": s} for n, v, s, _ in settings},
                          "services": services, "modules": modules}, indent=2))
        return 0
    print("Services")
    for name, state in services.items():
        print(f"  {name:<15} {state:<14} {core.SERVICES[name][1]}")
    print("\nSettings")
    for name, value, source, about in settings:
        print(f"  {name:<15} {value:<20} {about} ({source})")
    print(f"\n{len(modules)} modules. List them with `modules` and open one with `run NAME`.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kgirl.control", description="Control what kgirl runs and may do.")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("status", help="show services, settings and modules").add_argument("--json", action="store_true")
    sub.add_parser("modules", help="list every runnable module")
    p = sub.add_parser("run", help="run a module with your settings, for example `run life -- --help`")
    p.add_argument("name")
    p.add_argument("args", nargs=argparse.REMAINDER)
    for action in ("start", "stop"):
        p = sub.add_parser(action, help=f"{action} a service now")
        p.add_argument("name", choices=list(core.SERVICES))
        p.add_argument("--yes", action="store_true", help="do not ask first")
    p = sub.add_parser("set", help="change a setting")
    p.add_argument("name", choices=list(core.SETTINGS))
    p.add_argument("value")
    p.add_argument("--yes", action="store_true", help="do not ask first")
    p = sub.add_parser("reset", help="go back to a setting's default")
    p.add_argument("name", choices=list(core.SETTINGS))
    p.add_argument("--yes", action="store_true", help="do not ask first")
    args = ap.parse_args(argv)
    try:
        if args.cmd in (None, "status"):
            return _status(getattr(args, "json", False))
        if args.cmd == "modules":
            for name, about in core.modules().items():
                print(f"  {name:<15} {about}")
        elif args.cmd == "run":
            return core.run_module(args.name, args.args[1:] if args.args[:1] == ["--"] else args.args)
        elif args.cmd in ("start", "stop"):
            if args.cmd == "stop" and not _agreed(f"This stops: {core.SERVICES[args.name][1]}.", args.yes):
                return 1
            print(f"{args.name}: {core.switch_service(args.name, args.cmd)}")
        else:
            value = args.value if args.cmd == "set" else None
            if value is not None:
                core.check_value(args.name, value)
            new = value or core.SETTINGS[args.name].default
            warning = (core.SETTINGS[args.name].risky or {}).get(new)
            if warning and not _agreed(f"With {args.name} set to {new}, {warning}.", args.yes):
                return 1
            core.save(args.name, value)
            print(f"{args.name}: {new}. Applies to what you start with kgirl control from now on.")
    except core.ControlError as exc:
        print(f"kgirl control: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
