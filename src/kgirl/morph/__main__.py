"""`python -m kgirl.morph "what you want to do"`: a session that arranges itself around your request."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from ..control.core import ControlError, module_command
from . import core

HELP = """Say what you want to do, in your own words:
  morph "fix the failing login test"
  morph                                 ask me, and keep the session open

During a session:
  morph open 1                          open a suggestion, by number or name
  morph open data sales.csv             open any tool, with a file or request if it needs one

Make it yours:
  morph tools                           list every tool it can offer
  morph pin NAME / unpin NAME           always offer a tool, or stop
  morph hide NAME / unhide NAME         never offer a tool, or offer it again
  morph teach NAME "when I say this" -- MODULE ARGS
                                        add your own tool (`untaught NAME` removes it)

What it learns:
  morph status                          what it knows and how it ranks tools
  morph evolve / undo                   try to improve the ranking now, or go back one version
  morph learning on / off               start or stop learning from what you open
  morph forget --yes                    delete everything it learned"""


def _show(state: dict, shape: core.Shape) -> list[str]:
    tools = core.needs(state)
    print("Here's what fits:" if shape.sure else "I'm not sure what fits. These are good places to start:")
    for i, name in enumerate(shape.tools, 1):
        print(f"  {i}. {tools[name].title}  [{name}: {shape.why[name]}]")
    for note in shape.notes:
        print(f"  For this session: {note}.")
    return shape.tools


def _find(state: dict, key: str, shown: list[str]) -> str:
    if key.isdigit() and 1 <= int(key) <= len(shown):
        return shown[int(key) - 1]
    if key in core.needs(state):
        return key
    raise core.MorphError(f"no suggestion or tool called {key!r}; `tools` lists them")


def _evolve(state: dict) -> str:
    r = core.evolve(state)
    score = f"{r['before']:.2f} to {r['after']:.2f} on your {r['tested_on']} newest choices"
    return f"Evolved: {score}. `undo` goes back." if r["adopted"] else f"Kept the current version ({score}: not a clear gain)."


def _open(state: dict, name: str, request: str, extra: str = "") -> int:
    need = core.needs(state)[name]
    file = extra if extra and (Path.cwd() / extra).is_file() else ""
    steps = core.commands(need, extra if extra and not file else request, Path.cwd(), file)
    for module, *args in steps:
        module_command(module, args)                   # refuse before anything runs or is learned
    print(f"Opening: {need.title}", flush=True)
    settings = (state["session"] or {}).get("settings", {})
    code = core.launch(steps, settings)
    if code:
        print(f"{need.title} ended with code {code}. Its messages above say why.", file=sys.stderr)
    core.record(state, name)
    if core.due(state):
        print(_evolve(state))
    core.save(state)
    return code


def _ask(question: str) -> str:
    try:
        return input(question).strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return ""


def _session(state: dict, request: str) -> int:
    """Pick a number to open it, or say something else and the session rearranges. Enter finishes."""
    shown: list[str] = []
    line = request or _ask("What do you want to do? ")
    while line:
        try:
            if shown and line.isdigit():
                name, extra = _find(state, line, shown), ""
                need = core.needs(state)[name]
                if not core.missing(need) and any("{file}" in step for step in need.steps):
                    extra = _ask("Which file? (Enter if you already named it) ")
                _open(state, name, state["session"]["request"], extra)
                shown = _show(state, core.shape(state))
            else:
                shown = _show(state, core.shape(state, line))
                core.save(state)
        except (core.MorphError, ControlError) as exc:
            print(f"{exc}.")
        line = _ask("\nNumber to open, a new request, or Enter to finish: ")
    state["session"] = None
    core.save(state)
    return 0


def _status(state: dict) -> int:
    genome, tools = state["genome"], core.needs(state)
    print(f"Learning is {'on' if state['learning'] else 'off'}. {len(state['choices'])} choices remembered, "
          f"evolved {len(state['past'])} times.")
    labels = {"words": "words you use", "meaning": "meaning", "memory": "similar past requests",
              "habit": "what you open often", "next": "what you usually open next"}
    print("How much each thing counts when ranking tools (0 to 1):")
    for key, label in labels.items():
        print(f"  {label:<28} {genome[key]:.2f}")
    counts: dict[str, int] = {}
    for c in state["choices"]:
        counts[c["opened"]] = counts.get(c["opened"], 0) + 1
    for name, n in sorted(counts.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  opened {n}x: {tools[name].title if name in tools else name}")
    for key in ("pinned", "hidden", "taught"):
        if state[key]:
            print(f"{key.capitalize()}: {', '.join(state[key])}")
    print(f"Saved in {core.state_dir()}")
    return 0


def _teach(state: dict, argv: list[str]) -> str:
    split = argv.index("--")
    (name, *phrases), step = argv[:split] or [""], argv[split + 1:]
    if not re.fullmatch(r"[a-z][a-z0-9-]{1,30}", name) or name in core.NEEDS or name in VERBS or not phrases or not step:
        raise core.MorphError('use: teach NAME "when I say this" -- MODULE ARGS, with a new lower-case name')
    module_command(step[0], step[1:])                  # known module, allowed arguments
    state["taught"][name] = {"title": phrases[0], "phrases": phrases, "step": step}
    return f"Learned {name}. It runs: kgirl {' '.join(step)}"


VERBS = ("open", "tools", "pin", "unpin", "hide", "unhide", "teach", "untaught", "status", "evolve", "undo",
         "learning", "forget", "help")


DONE = {"pin": "always offered", "unpin": "no longer pinned", "hide": "hidden", "unhide": "can be offered again",
        "untaught": "removed"}


def _is_command(argv: list[str], state: dict) -> bool:
    """`open 1` is a command; `open my sales data` is a request."""
    verb, rest = argv[0], argv[1:]
    if verb not in VERBS:
        return False
    if verb in ("open", "pin", "unpin", "hide", "unhide", "untaught"):
        return not rest or rest[0].isdigit() or rest[0] in core.needs(state)
    if verb == "teach":
        return "--" in rest
    if verb == "learning":
        return rest in (["on"], ["off"])
    return not rest or (verb == "forget" and rest == ["--yes"])


def _command(state: dict, argv: list[str]) -> int:
    verb, rest = argv[0], argv[1:]
    if verb == "help":
        print(HELP)
        return 0
    if verb == "status":
        return _status(state)
    if verb == "tools":
        for name, need in core.needs(state).items():
            lacking = core.missing(need)
            print(f"  {name:<14} {need.title}" + (f" (needs {', '.join(lacking)})" if lacking else "")
                  + (" (hidden)" if name in state["hidden"] else ""))
        return 0
    if verb in ("open", "pin", "unpin", "hide", "unhide", "untaught"):
        if not rest:
            raise core.MorphError(f"{verb} what? Add a name; `tools` lists them")
        session = state["session"]
        name = _find(state, rest[0], core.shape(state).tools if session else [])
        if verb == "open":
            return _open(state, name, session["request"] if session else "", " ".join(rest[1:]))
        if verb == "untaught" and state["taught"].pop(name, None) is None:
            raise core.MorphError(f"{name} is built in; `hide {name}` stops it being offered")
        for key, on, off in (("pinned", "pin", "unpin"), ("hidden", "hide", "unhide")):
            if name in state[key] and verb in (on, off, "untaught"):
                state[key].remove(name)
            if verb == on:
                state[key].append(name)
        print(f"{name}: {DONE[verb]}.")
    elif verb == "teach":
        print(_teach(state, rest))
    elif verb == "evolve":
        print(_evolve(state))
    elif verb == "undo":
        core.undo(state)
        print("Back to the previous version.")
    elif verb == "learning":
        state["learning"] = rest == ["on"]
        print(f"Learning is {rest[0]}.")
    core.save(state)
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["-h"], ["--help"]):
        print(HELP)
        return 0
    try:
        if argv[:1] == ["forget"] and argv[1:] in ([], ["--yes"]):      # works even when the state is damaged
            if not argv[1:]:
                print("This deletes everything it learned, plus your pins and taught tools. Add --yes to confirm.",
                      file=sys.stderr)
                return 1
            core.forget()
            print("Forgotten.")
            return 0
        state = core.load()
        if argv and _is_command(argv, state):
            return _command(state, argv)
        if sys.stdin.isatty():
            return _session(state, " ".join(argv))
        if not argv:
            print(HELP)
            return 0
        _show(state, core.shape(state, " ".join(argv)))
        core.save(state)
        print("Open one with `open NUMBER`.")
        return 0
    except (core.MorphError, ControlError) as exc:
        print(f"kgirl morph: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
