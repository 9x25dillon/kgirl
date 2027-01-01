"""Jev's action space: a closed set of operations over a numbered element table.

The model answers every step with exactly one line:

    OP [INDEX] [:: ARG]

    OPEN 3            CLICK 7            SEARCH :: tokenizer padding
    EDIT 4            TYPE_TEXT 2        DONE :: fixed off-by-one in window()
    RUN               SCROLL_DOWN        BLOCKED :: needs an API key

Safety invariants (enforced here, not trusted to the model):
  * OP must be in the environment's closed set
  * INDEX must exist in the *current* observation table
  * ARG is inert text (search words / a summary), clipped, never executed
Anything else is an invalid decision and costs the agent a step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..llm.schemas import JEV_STEP, parse as parse_schema


@dataclass(frozen=True)
class OpSpec:
    name: str
    needs_target: bool = False
    needs_arg: bool = False
    terminal: bool = False
    help: str = ""


@dataclass(frozen=True)
class Decision:
    op: str
    target: int | None = None
    arg: str = ""
    raw: str = ""


class InvalidDecision(ValueError):
    pass


_LINE = re.compile(r"^\s*([A-Za-z_]+)(?:\s*\[?\s*(\d+)\s*\]?)?\s*(?:(?:::|:|-)\s*(.*))?\s*$")
_BARE_ARG = re.compile(r"^\s*([A-Za-z_]+)\s+(.+?)\s*$")   # `SEARCH some words`, without the `::`


def _format_decision_line(op: str, target: int | None, arg: str) -> str:
    parts = [op]
    if target is not None:
        parts.append(str(target))
    if arg:
        parts.append(f":: {arg}")
    return " ".join(parts)


def _validate_decision(op: str, target: int | None, arg: str, raw: str, specs: dict[str, OpSpec],
                       n_elements: int) -> Decision:
    if op not in specs:
        raise InvalidDecision(f"unknown op {op!r}; allowed: {', '.join(specs)}")
    spec = specs[op]
    if spec.needs_target:
        if target is None:
            raise InvalidDecision(f"{op} needs an element index")
        if not 0 <= target < n_elements:
            raise InvalidDecision(f"index {target} not in table (0..{n_elements - 1})")
    elif target is not None and not spec.needs_arg:
        target = None  # tolerate a stray number on target-less ops
    if spec.needs_arg and not arg:
        raise InvalidDecision(f"{op} needs `:: text`")
    return Decision(op, target, arg, raw)


def parse_decision(text: str, specs: dict[str, OpSpec], n_elements: int, max_arg: int = 160) -> Decision:
    obj = parse_schema(text, JEV_STEP)
    if obj is not None:
        op = obj["op"].strip().upper()
        target = obj.get("target")
        arg = (obj.get("arg") or "").strip()[:max_arg]
        spec = specs.get(op)
        canonical_target = target if (spec is not None and spec.needs_target) else None
        canonical_arg = arg if (spec is not None and spec.needs_arg) else ""
        raw = _format_decision_line(op, canonical_target, canonical_arg)
        return _validate_decision(op, target, arg, raw, specs, n_elements)
    line = next((ln.strip().strip("`*> ") for ln in (text or "").splitlines() if ln.strip().strip("`")), "")
    m = _LINE.match(line)
    if not m:
        bare = _BARE_ARG.match(line)
        spec = specs.get(bare.group(1).upper()) if bare else None
        if spec is None or not spec.needs_arg or spec.needs_target:
            raise InvalidDecision(f"unparseable decision: {clip(line)!r}")
        return Decision(spec.name, None, bare.group(2).strip("\"'")[:max_arg], line)
    op = m.group(1).upper()
    target = int(m.group(2)) if m.group(2) is not None else None
    arg = (m.group(3) or "").strip()[:max_arg]
    return _validate_decision(op, target, arg, line, specs, n_elements)


def clip(s: str, n: int = 80) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def grammar(specs: dict[str, OpSpec]) -> str:
    rows = []
    for s in specs.values():
        form = s.name + (" <i>" if s.needs_target else "") + (" :: <text>" if s.needs_arg else "")
        rows.append(f"  {form:<24} {s.help}")
    return "\n".join(rows)
