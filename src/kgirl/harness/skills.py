"""Skill forge: crystallize recurring verified routines into named, exportable skills.

    trajectories (Soup) ──group by (scope, routine shape)──▶ candidates
        support ≥ k  and  mean utility ≥ u  ──▶ Skill
            ├─ stored in Soup as kind="skill" (recallable, credit-bearing)
            └─ exported as Claude Code skills:  <dir>/<name>/SKILL.md

A routine's *shape* is its op sequence plus target keys, with search words and
summaries stripped, so "fix mean() in calc.py" and "fix mean() denominator" that
took the same path through the same symbols fold into one skill. The skill's
description is built from the goals that produced it; its steps are rendered as
instructions a human or Claude Code can follow, ending with the verifier that
proved it.

Level 0 mechanics (grouping, thresholds). Whether a forged skill transfers to a
*new* task is exactly what the support/utility evidence in its header tracks.

Trust boundary (KFM-11): goals, SEARCH args, file names and the verifier reach
this module from callers (a model via MCP `jev_swarm_task`), and SKILL.md is
read back as instructions. So only `active` trajectories are forged, every
caller-supplied string is collapsed to one capped line before it is grouped,
stored or rendered, and forged skills enter Soup `staged`: a person promotes them.

Idempotence: `forge` may run any number of times (every `evolve` pass runs it). A skill is identified by its
group key, the (scope, routine shape) its trajectories share. When a skill with that key is already in Soup (in
any status: one a person retired stays retired) its support and utility are refreshed in place and no second
fragment is made; the support is *set* to what the trajectories now show, never added to.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .soup import Soup
from .util import inline

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STOP = frozenset("a an and the to of in on for is it be make makes made fix fixes when with this that "
                  "pass passes wrong bug please should".split())
GOAL_CAP, ARG_CAP, PATH_CAP = 200, 120, 160
MIN_SUPPORT, MIN_UTILITY = 2, 0.5      # defaults, and the floors MCP callers cannot go below


@dataclass
class Skill:
    name: str
    scope: str
    description: str
    steps: list[dict]
    goals: list[str]
    support: int
    utility: float
    verify: list[str] | None
    sources: list[int] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    group: str = ""            # identity of the routine: hash of (scope, shape)
    fragment: int | None = None  # the Soup fragment holding this skill, once stored

    def shape(self) -> str:
        return " → ".join(f"{s['op']}({s['key']})" if s.get("key") else s["op"] for s in self.steps)

    def instructions(self) -> list[str]:
        out = []
        for s in self.steps:
            op, key, arg = s["op"], inline(s.get("key", ""), ARG_CAP), inline(s.get("arg", ""), ARG_CAP)
            if op == "SEARCH":
                out.append(f"Search the repo for: {arg}")
            elif op == "OPEN":
                out.append(f"Open `{key}` and read it.")
            elif op == "EDIT":
                out.append(f"Edit `{key}` toward the goal (smallest change that satisfies it).")
            elif op == "BLAST":
                out.append(f"Check the blast radius of `{key}` before changing it.")
            elif op == "RUN":
                cmd = _command(self.verify) or "the project's verification command"
                out.append(f"Run `{cmd}` and read the result.")
            elif op == "DONE":
                out.append("Stop when the verifier passes; summarize what changed.")
        return out

    def to_skill_md(self) -> str:
        desc = inline(self.description, 1024).replace('"', "'")
        lines = ["---", f"name: {self.name}", f'description: "{desc}"', "---", "",
                 f"# {self.name}", "",
                 f"Forged by the kgirl harness from {self.support} verified run(s) in `{inline(self.scope, PATH_CAP)}` "
                 f"(mean utility {self.utility:.2f}). Shape: `{inline(self.shape(), 1024)}`.", "",
                 "## When to use", ""]
        lines += [f"- {inline(g, GOAL_CAP)}" for g in self.goals[:5]]
        lines += ["", "## Steps", ""]
        lines += [f"{i}. {s}" for i, s in enumerate(self.instructions(), 1)]
        if self.files:
            lines += ["", "## Files this skill has changed", ""] + [f"- `{inline(f, PATH_CAP)}`" for f in self.files]
        if self.verify:
            lines += ["", "## Verify", "", "```bash", _command(self.verify), "```"]
        lines += ["", f"<!-- kgirl-skill sources={self.sources} -->", ""]
        return "\n".join(lines)


def _command(argv: list[str] | None) -> str:
    return inline(" ".join(str(a) for a in argv or []), 400)


def _clean_steps(steps: list) -> list[dict]:
    out = []
    for s in steps:
        if not isinstance(s, dict) or not s.get("op"):
            continue
        out.append({"op": inline(str(s["op"]), 16), "key": inline(str(s.get("key", "")), ARG_CAP),
                    "arg": inline(str(s.get("arg", "")), ARG_CAP)})
    return out


def _shape_key(steps: list[dict]) -> tuple:
    return tuple((s["op"], s.get("key", "")) for s in steps)


def _name(goals: list[str], files: list[str]) -> str:
    words = Counter(w.lower() for g in goals for w in _WORD.findall(g) if w.lower() not in _STOP and len(w) > 2)
    top = [w for w, _ in words.most_common(3)]
    stem = files[0].rsplit("/", 1)[-1].rsplit(".", 1)[0] if files else ""
    parts = ([stem] if stem and stem not in top else []) + top
    name = "-".join(parts)[:48].strip("-") or "routine"
    return re.sub(r"[^a-z0-9-]+", "-", name.lower())


def group_key(scope: str, shape: tuple) -> str:
    return hashlib.sha1(json.dumps([scope, shape], ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _stored_skills(soup: Soup) -> tuple[dict[str, tuple[int, str]], dict[tuple[str, str], int]]:
    """The skills already in Soup: {group key: (fragment id, status)}, and {(scope, name): id} for ones stored
    before group keys existed."""
    by_group: dict[str, tuple[int, str]] = {}
    by_name: dict[tuple[str, str], int] = {}
    for f in soup.all(kind="skill"):
        if f.source != "forge":
            continue
        try:
            rec = json.loads(f.data or "{}")
        except ValueError:
            continue
        if rec.get("group"):
            by_group.setdefault(rec["group"], (f.id, f.status))
        elif rec.get("name"):
            by_name.setdefault((f.scope, rec["name"]), f.id)
    return by_group, by_name


def forge(soup: Soup, min_support: int = MIN_SUPPORT, min_utility: float = MIN_UTILITY, store: bool = True) -> list[Skill]:
    groups: dict[tuple, list] = defaultdict(list)
    for f in soup.all(status="active", kind="trajectory"):     # staged/retired runs carry no forging weight
        if not f.data:
            continue
        try:
            rec = json.loads(f.data)
        except ValueError:
            continue
        steps = _clean_steps(rec.get("steps") or [])
        if not steps:
            continue
        groups[(inline(f.scope, PATH_CAP), _shape_key(steps))].append((f, rec))
    skills: list[Skill] = []
    by_group, by_name = _stored_skills(soup) if store else ({}, {})
    for (scope, shape), members in groups.items():
        support = sum(f.support for f, _ in members)
        utility = sum(f.utility * f.support for f, _ in members) / max(1, support)
        if support < min_support or utility < min_utility:
            continue
        goals = list(dict.fromkeys(inline(str(rec.get("goal", "")), GOAL_CAP) for _, rec in members))
        files = sorted({inline(str(p), PATH_CAP) for _, rec in members for p in rec.get("files", [])})
        verify = next(([inline(str(a), ARG_CAP) for a in rec["verify"]] for _, rec in members
                       if isinstance(rec.get("verify"), list) and rec["verify"]), None)
        steps = _clean_steps(members[0][1]["steps"])
        sk = Skill(_name(goals, files), scope, "", steps, goals, support, utility, verify,
                   [f.id for f, _ in members], files, group_key(scope, shape))
        sk.description = (f"Verified routine for tasks like '{goals[0]}' in {scope}: "
                          f"{' → '.join(s['op'] for s in steps)}"
                          + (f" on {', '.join(files)}" if files else "") + ".")
        skills.append(sk)
        if store:
            record = json.dumps({"name": sk.name, "steps": steps, "goals": goals, "verify": verify,
                                 "sources": sk.sources, "group": sk.group, "support": support,
                                 "utility": round(utility, 4)})
            known = by_group.get(sk.group, (by_name.get((scope, sk.name)), None))[0]
            if known is not None:               # forged before: refresh its evidence, make no second skill
                soup.update_data(known, record, support=support, detail=f"forge refresh support={support}")
                sk.fragment = known
            else:
                sk.fragment = soup.add(f"skill {sk.name}: {sk.description}", kind="skill", tags=",".join(files),
                                       source="forge", scope=scope, status="staged", data=record)
                soup.update_data(sk.fragment, record, support=support, detail="forge: support from trajectories")
                by_group[sk.group] = (sk.fragment, "staged")
    return sorted(skills, key=lambda s: (-s.support, s.name))


def export(skills: list[Skill], directory: str | Path, overwrite: bool = False) -> list[Path]:
    """Write Claude Code skills. Existing hand-written skills are never overwritten unless asked."""
    root = Path(directory)
    written = []
    for sk in skills:
        d = root / sk.name
        f = d / "SKILL.md"
        if f.exists() and not overwrite and "kgirl-skill sources=" not in f.read_text(encoding="utf-8"):
            continue
        d.mkdir(parents=True, exist_ok=True)
        f.write_text(sk.to_skill_md(), encoding="utf-8")
        written.append(f)
    return written
