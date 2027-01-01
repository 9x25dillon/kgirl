#!/usr/bin/env python3
"""Gather the real kgirl into kgirl.js, so the comprehendor is made of it.

    python3 gather.py [path to a kgirl checkout]

Reads source files only. Runs nothing from them, changes nothing in them.
"""
import ast, json, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parents[1] / "worktrees/kgirl-unified-app").resolve()
SRC = REPO / "src/kgirl"

# One plain sentence each. Written by hand from each part's own notes.
PLAIN = {
"access_rules": "The list of things kgirl's tools may never touch: secret files, administrator commands and forced deletion.",
"control": "One place to open any part of kgirl, start or stop its services, and choose what it may do.",
"hookdept": "Turns a sentence like 'warn me before pushing' into a small tested safety check for your coding agents.",
"morph": "You say what you want to do, and it offers the few tools that fit. It learns from the ones you open.",
"unified": "One command that leads to everything: tools, settings, voice chat, and a page showing what you have.",
"agency": "Decides whether an action may go ahead, and falls back to stopping when it can't be sure. Every decision is written down.",
"camp": "A training ground. It teaches a small loop a world, swaps that world for another, and measures how it recovers.",
"chirality": "Tracks handedness: which way a change was made, what it cost, and whether it can be turned back.",
"data_analyzer": "Reads your data files offline, finds patterns in them and draws the results.",
"dual": "The two minds. One keeps learning and changing. The other works for you, and judges whether the first one really got better.",
"ecse": "Notices a rule being broken, writes the rule down exactly, tests it, then guards it from then on.",
"efl": "Measures how things fall into step, and how a disturbed field settles again.",
"eos_moe": "A library of small matrices stored under prime-number addresses, with a guide that picks which one answers.",
"evolve": "Breeds many different good answers and keeps the best of every kind, instead of chasing one winner.",
"fboy": "Tries blending several small skills inside one model without them bleeding into each other.",
"flash1214": "Would let kgirl swap in the DeepSeek Flash model and swap back out safely. The model's main files aren't on this computer.",
"flotensuation": "The coloured terminal window where the two minds sit side by side over your wallpapers.",
"guild": "Specialists that must prove themselves on real work before anyone listens to them. Switched off unless you turn it on.",
"hardware": "Looks at your phone link and backup disk and reports what's connected. It only looks.",
"iwme": "Asks whether memory changes what happens, or only how it is seen, and checks the parts that can be computed.",
"life": "Treats kgirl as something alive: energy, order and rest, moving by one equation.",
"main": "The older doorway: a small web service that asks several models and checks how much they agree.",
"neutronics": "Learns to predict reactor-core physics from real simulation data.",
"nihiline": "Your glowing-chemistry lab, as code: light that shows how much of a cancer marker is there.",
"numbskull": "Finds your Numbskull project and proves each of its parts still works.",
"nurea_backend": "Does the heavy matrix work that your NuRea simulator asks for.",
"paths": "Knows where your other projects live on this computer.",
"resonance": "Finds rhythm and self-similarity in signals, and locks onto a beat.",
"setup": "Installs the older Numbskull embedding tools.",
"studio": "Talks to your local models, seats them as a council, and keeps what they made.",
"suite_status": "Tells you what is installed and what is missing, without touching anything.",
"tauls": "Your own language model, trained from scratch on your own projects.",
"telemetry": "Hands real measurements to demos, so they don't run on made-up noise.",
"temper": "The gate a new model has to pass before it may replace the old one.",
"truth": "Writes down what was claimed, how it was measured and what failed, so none of it can quietly change.",
"vessel": "Measures what makes a model itself, and defends that while everything else changes.",
"harness.agent_service": "Edits your projects for you: every change shown, recorded and undoable. Your coding agents all share it.",
"harness.assistant": "The one who answers. It gathers memory, maps and models behind a single question.",
"harness.atlas": "The map of all your code: what exists, what uses what, and what a change would touch.",
"harness.cli": "Everything kgirl can do, as typed commands.",
"harness.cli_mind": "The typed commands for talking, building, writing and learning.",
"harness.console": "The web window over kgirl: conversations, memory, code and jobs in one place.",
"harness.cpu": "Spreads heavy work across your processor so nothing freezes.",
"harness.doctor": "Checks kgirl's health and tells you what's wrong.",
"harness.edge_startup": "Wakes the phone link and the backup disk when kgirl starts.",
"harness.helix": "Keeps the books on a long job: code tracks the state while models write the pieces.",
"harness.hermes": "The messenger. Carries word between parts and decides which model hears it.",
"harness.holo": "Small overlapping memories that each remember where they came from.",
"harness.jev": "Short-lived helpers. Many try the same task, and the best attempt survives.",
"harness.llm": "The voices: the code that speaks to each model.",
"harness.mcp_server": "Lets Claude, Codex and the others use kgirl's abilities.",
"harness.metabolism": "Lets the work itself tire kgirl out or restore it, by the life equation.",
"harness.mind": "Remembers your conversations, reflects on them, writes, builds, and acts on your computer.",
"harness.nexus": "Where it meets. Joins memory, map and habit into one plan before anything is touched.",
"harness.report": "Writes a readable report on how your projects are built.",
"harness.sft": "Turns proven work into lessons a model can train on.",
"harness.skills": "Notices what you do again and again, and turns it into a named skill.",
"harness.soup": "The memory. New things stay on trial until they've earned their place.",
"harness.ui": "The split-screen terminal: talk on one side, work on the other.",
"harness.voice": "Decides what a spoken request may do, and asks you again before anything that matters.",
"harness.util": "Small tools the other parts share.",
}
# How it stands today, from the 29 Dec 2026 survey of what is really running.
HELD = {
"flash1214": "On hold. The model's main files aren't here, and the safety gates are closed.",
"camp": "An experiment. Three of its seven drills pass and four fail, and it says so.",
"fboy": "An experiment on toy-sized models.",
"chirality": "An experiment. Its larger ideas haven't been measured yet.",
"guild": "Built, and switched off until you turn it on.",
"harness.helix": "Built and tested, but its record is empty: it hasn't been used yet.",
"dual": "Runs every night at 02:30. So far every new version was refused and rolled back.",
}

def children(d): return [p for p in sorted(d.iterdir()) if p.name not in ("__pycache__", "__init__.py", "__main__.py")]
things = {}
for p in children(SRC):
    if p.name == "harness": continue
    if p.suffix == ".py": things[p.stem] = p
    elif p.is_dir() and any(p.rglob("*.py")): things[p.name] = p
for p in children(SRC / "harness"):
    if p.suffix == ".py": things["harness." + p.stem] = p
    elif p.is_dir() and any(p.rglob("*.py")): things["harness." + p.name] = p

def files(p): return [p] if p.is_file() else sorted(f for f in p.rglob("*.py") if "__pycache__" not in f.parts)
def owner(mod):
    """dotted name after 'kgirl.' -> thing"""
    a = mod.split(".")
    return next((k for k in (".".join(a[:2]), a[0]) if k in things), None)
def imported(tree, f, top=SRC, pkg="kgirl"):
    here = [pkg, *f.relative_to(top).with_suffix("").parts] if top else []
    is_init = f.name == "__init__.py"
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names: yield a.name
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                if not here: continue
                base = here[:len(here) - n.level]
                m = ".".join(base + ([n.module] if n.module else []))
            else: m = n.module or ""
            yield m
            for a in n.names: yield m + "." + a.name
def firstline(n): return " ".join((ast.get_docstring(n) or "").split("\n\n")[0].split())

out, needs, skipped = {}, {}, []
for k, p in things.items():
    inner, uses, doc = [], set(), ""
    for f in files(p):
        text = f.read_text(errors="replace")
        try: tree = ast.parse(text)
        except SyntaxError: skipped.append(str(f.relative_to(REPO))); continue
        d = ast.get_docstring(tree) or ""
        if d and (not doc or f == p / "__init__.py"): doc = d
        for m in imported(tree, f):
            if m.startswith("kgirl."):
                o = owner(m[6:])
                if o and o != k: uses.add(o)
        if not text.strip(): continue
        defs = [[n.name, firstline(n)] for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_")]
        # its body: what it does, without the import lines every file opens with
        own = [ast.get_source_segment(text, n) or "" for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
        body = re.sub(r"\s+", " ", re.sub(r'"""[\s\S]*?"""', "", " ".join(own))).strip()
        inner.append({"file": str(f.relative_to(p)) if p.is_dir() else f.name, "lines": text.count("\n") + 1,
                      "about": firstline(tree), "does": defs, "text": (body or text)[:900]})
    needs[k] = uses
    out[k] = {"plain": PLAIN.get(k, ""), "held": HELD.get(k, ""), "own": doc, "path": str(p.relative_to(REPO)),
              "inner": inner, "lines": sum(i["lines"] for i in inner), "checks": 0}
for t in (REPO / "tests").rglob("test_*.py"):
    try: tree = ast.parse(t.read_text(errors="replace"))
    except SyntaxError: continue
    hit = {owner(m[6:]) for m in imported(tree, t, top=None) if m.startswith("kgirl.")} - {None}
    n = sum(isinstance(x, ast.FunctionDef) and x.name.startswith("test") for x in ast.walk(tree))
    for k in hit: out[k]["checks"] += n
for k in out:
    out[k]["needs"] = sorted(needs[k])
    out[k]["leans"] = sorted(o for o in out if k in needs[o])

git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
meta = {"at": time.strftime("%-d %B %Y, %H:%M"), "commit": git("rev-parse", "--short", "HEAD") or "kgirl-unified", "things": len(out),
        "files": sum(len(o["inner"]) for o in out.values()), "lines": sum(o["lines"] for o in out.values())}
(HERE / "kgirl.js").write_text("window.KGIRL=" + json.dumps({"meta": meta, "things": out}, ensure_ascii=False).replace("</", "<\\/") + ";\n")
print(meta, "| unreadable:", skipped or "none", "| no plain words yet:", [k for k in out if not out[k]["plain"]] or "none")
if __name__ == "__main__" and "-v" in sys.argv:
    for k, o in sorted(out.items(), key=lambda x: -len(x[1]["leans"])): print(f"{k:24} leaned on by {len(o['leans']):2}  needs {len(o['needs']):2}  files {len(o['inner']):2}  checks {o['checks']}")
