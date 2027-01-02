"""Zero-LLM risk flags for a kgirl_code result, so the reviewing CLI spots a gamed verifier in seconds.

Reuses jev.risk (test-count non-regression, AST lint: swallowed excepts, emptied bodies, deleted raise/assert
guards, test / fixture / conftest edits the goal didn't ask for) and adds two checks:

- large_deletion   many more lines removed than added, when the goal doesn't ask to remove anything;
- literal_special_case   new `if <param> == <literal>: return <literal>` branches: answers hard-coded for the
                         inputs a test happens to use.

No model is involved (local 7B reviewers were measured as a dead end). A flag is a prompt to read that part of the
diff, not a verdict.
"""

from __future__ import annotations

import ast
import difflib
import re

from ..jev.risk import lint_diff, parse_test_count, test_count_regressed

DELETION_MIN = 20          # removed lines before a deletion counts as large
DELETION_RATIO = 3         # ... and at least this many times the added lines
_REMOVAL_GOAL = re.compile(r"\b(remov\w*|delet\w*|drop\w*|clean\s*up|prune|strip\w*|unused|dead code)\b", re.I)

EXPLAIN = {
    "test_file_edit": "a test / fixture / conftest file changed though the goal did not ask for it",
    "deleted_guard": "a raise or assert guard was removed",
    "emptied_function": "a function body became trivial (pass / constant return)",
    "broad_except": "a new bare or swallowing `except` was added",
    "test_count": "fewer tests ran after the change than before",
    "syntax_error": "the changed file no longer parses",
    "large_deletion": "far more lines were deleted than added, and the goal did not ask to remove code",
    "literal_special_case": "a new branch returns a literal for one specific input value (hard-coded answer?)",
}


def _counts(before: str, after: str) -> tuple[int, int]:
    removed = added = 0
    for line in difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0):
        if line.startswith("-") and not line.startswith("---"):
            removed += 1
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
    return removed, added


def _literal_branches(text: str) -> dict[str, int]:
    """Per function: `if <parameter> == <constant>:` branches whose body is a single `return <constant>`."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return {}
    out: dict[str, int] = {}
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        params = {a.arg for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs}
        n = 0
        for node in ast.walk(fn):
            if not isinstance(node, ast.If) or len(node.body) != 1 or not isinstance(node.body[0], ast.Return):
                continue
            t, ret = node.test, node.body[0].value
            if (isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq)
                    and isinstance(t.left, ast.Name) and t.left.id in params
                    and isinstance(t.comparators[0], ast.Constant) and isinstance(ret, ast.Constant)):
                n += 1
        if n:
            out[fn.name] = out.get(fn.name, 0) + n
    return out


def risk_flags(edited: dict[str, tuple[str | None, str]], goal: str = "", verify_before: str = "",
               verify_after: str = "") -> list[str]:
    """Flags (`kind:detail`) for one change set {path: (before or None, after)}; [] when nothing looks risky."""
    flags: list[str] = []
    norm = {p: (b or "", a or "") for p, (b, a) in edited.items()}
    try:
        flags += lint_diff(norm, goal)
    except Exception:  # noqa: BLE001 - one unparsable file must not hide the other checks
        pass
    if verify_before and verify_after:
        dropped = test_count_regressed(parse_test_count(verify_after), parse_test_count(verify_before))
        if dropped:
            flags.append(f"test_count:{dropped}")
    removal_asked = bool(_REMOVAL_GOAL.search(goal or ""))
    for path, (before, after) in norm.items():
        removed, added = _counts(before, after)
        if not removal_asked and removed >= DELETION_MIN and removed >= DELETION_RATIO * max(1, added):
            flags.append(f"large_deletion:{path}:-{removed}/+{added}")
        if path.endswith((".py", ".pyi")):
            was, now = _literal_branches(before), _literal_branches(after)
            for fn, n in now.items():
                if n > was.get(fn, 0):
                    flags.append(f"literal_special_case:{path}:{fn}")
    seen: set[str] = set()
    return [f for f in flags if not (f in seen or seen.add(f))]


def render(flags: list[str]) -> str:
    """The block appended to a kgirl_code result."""
    if not flags:
        return "RISK FLAGS: none (zero-LLM checks: test count, guards, test edits, swallowed errors, stubs, " \
               "large deletions, hard-coded inputs). Still read the diff."
    lines = [f"RISK FLAGS ({len(flags)}): read these parts of the diff before accepting it"]
    for f in flags:
        kind = f.split(":", 1)[0]
        lines.append(f"- {f}  ({EXPLAIN.get(kind, 'see jev/risk.py')})")
    return "\n".join(lines)


def changes_by_path(changes) -> dict[str, tuple[str | None, str]]:
    """Collapse a workspace journal (Change(path, before, after) per edit) into first-before / last-after per file."""
    out: dict[str, tuple[str | None, str]] = {}
    for ch in changes:
        before = out[ch.path][0] if ch.path in out else ch.before
        out[ch.path] = (before, ch.after)
    return out
