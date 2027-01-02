"""Bounded historical routine guidance for Mind; never executable instructions.

Only active, relevant routines in the conversation's scope are shown. Reading a
candidate does not promote it, update its utility, or establish that it was used.
"""
from __future__ import annotations

import json

from ..jev.intuition import goal_similarity
from ..util import estimate_tokens, inline


def routine_context(soup, goal: str, scope: str | None, budget_tokens: int = 300,
                    limit: int = 3) -> list[tuple[int, str]]:
    """Return complete JSON records, best first, with the IDs that supplied them."""
    goal = inline(goal, 200)
    if not goal or budget_tokens <= 0 or limit <= 0:
        return []
    candidates: list[tuple[float, int, str]] = []
    for fragment in soup.all(status="active", kind="trajectory"):
        # An unscoped conversation must not silently mix unrelated repositories.
        if fragment.scope not in ("*", scope or "*") or not fragment.data:
            continue
        try:
            record = json.loads(fragment.data)
        except (TypeError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        prior_goal, steps = record.get("goal"), record.get("steps")
        if not isinstance(prior_goal, str) or not isinstance(steps, list) or not steps:
            continue
        if any(not isinstance(step, dict)
               or not isinstance(step.get("op"), str) or not step["op"].strip()
               or not isinstance(step.get("key", ""), str)
               or not isinstance(step.get("arg", ""), str) for step in steps):
            continue
        prior_goal = inline(prior_goal, 200)
        if not prior_goal:
            continue
        similarity = goal_similarity(goal, prior_goal)
        if similarity < 0.35:
            continue
        line = json.dumps({
            "fragment_id": fragment.id,
            "goal": inline(prior_goal, 160),
            "scope": fragment.scope,
            "similarity": round(similarity, 3),
            "utility": round(fragment.utility, 3),
            "steps": [
                {"op": inline(step["op"], 16),
                 "key": inline(step.get("key", ""), 96),
                 "arg": inline(step.get("arg", ""), 96)}
                for step in steps[:3]
            ],
            "remaining_steps": max(0, len(steps) - 3),
        }, ensure_ascii=True)
        candidates.append((similarity * (0.5 + fragment.utility), fragment.id, line))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    selected: list[tuple[int, str]] = []
    used = 0
    for _, fid, line in candidates:
        cost = estimate_tokens(line) + (1 if selected else 0)
        if used + cost > budget_tokens:
            continue
        selected.append((fid, line))
        used += cost
        if len(selected) >= min(limit, 3):
            break
    return selected
