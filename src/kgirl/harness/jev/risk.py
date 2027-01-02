"""Deterministic, zero-LLM false-positive defenses for Jev coding swarms.

Three checks (COMMON rule 8 — no local LLM as judge or reviewer):
  1. Test-count non-regression (`parse_test_count`, `test_count_regressed`):
     rejects `exit == 0` when 0 tests ran or when fewer tests executed than at baseline.
  2. Pure-AST diff risk lint (`lint_diff`):
     flags newly added bare/swallowing excepts, emptied function bodies, deleted
     `raise`/`assert` guards, and edits to test/fixture/conftest files not named in the goal.
  3. Diff size (`diff_lines`):
     changed content lines for deterministic winner tie-breaking.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

_TEST_OR_FIXTURE = re.compile(
    r"(^|/)(tests?/|test_[^/]*$|[^/]*_test\.[^/]*$|conftest\.py$|fixtures?[^/]*\.[^/]*$)",
    re.I,
)

# pytest summary outcomes that count as executed tests (skipped/deselected deliberately excluded)
_PYTEST_EXECUTED = re.compile(r"\b(\d+)\s+(?:passed|failed|errors?|xfailed|xpassed)\b", re.I)
_PYTEST_ZERO = re.compile(r"\b(?:no tests ran|collected 0 items)\b", re.I)

# unittest: `Ran 5 tests in 0.002s` + optional `OK (skipped=2)`
_UNITTEST_RAN = re.compile(r"^Ran\s+(\d+)\s+tests?\s+in\b", re.M)
_UNITTEST_SKIPPED = re.compile(r"\bskipped=(\d+)\b")

# node --test: `ℹ tests 6` / `ℹ skipped 1` or TAP `# tests 6` / `# skipped 1`
_NODE_TESTS = re.compile(r"(?:ℹ|#)\s*tests\s+(\d+)")
_NODE_SKIPPED = re.compile(r"(?:ℹ|#)\s*skipped\s+(\d+)")

# cargo test: `test result: ok. 4 passed; 0 failed;`
_CARGO_RESULT = re.compile(r"test result:\s*(?:ok|FAILED)\.\s*(\d+)\s+passed;\s*(\d+)\s+failed")


def parse_test_count(output: str) -> int | None:
    """Parse the number of executed (non-skipped) tests from verifier output, or None if unrecognized."""
    text = output or ""
    if not text.strip():
        return None

    # 1. unittest (`Ran N tests in ...`)
    m_unit = list(_UNITTEST_RAN.finditer(text))
    if m_unit:
        ran = int(m_unit[-1].group(1))
        tail = text[m_unit[-1].end():]
        m_skip = _UNITTEST_SKIPPED.search(tail)
        skipped = int(m_skip.group(1)) if m_skip else 0
        return max(0, ran - skipped)

    # 2. pytest summary lines (prefer the last summary line containing outcome counts)
    for line in reversed(text.splitlines()):
        counts = [int(x) for x in _PYTEST_EXECUTED.findall(line)]
        if counts and (" in " in line or "===" in line or re.search(r"\b(?:passed|failed|errors?)\b", line)):
            return sum(counts)
    if _PYTEST_ZERO.search(text):
        return 0

    # 3. node --test / TAP summary
    m_node = list(_NODE_TESTS.finditer(text))
    if m_node:
        total = int(m_node[-1].group(1))
        m_nskip = list(_NODE_SKIPPED.finditer(text))
        skipped = int(m_nskip[-1].group(1)) if m_nskip else 0
        return max(0, total - skipped)

    # 4. cargo test
    m_cargo = list(_CARGO_RESULT.finditer(text))
    if m_cargo:
        return int(m_cargo[-1].group(1)) + int(m_cargo[-1].group(2))

    return None


def test_count_regressed(ran: int | None, baseline: int | None) -> str | None:
    """Return a plain-words rejection reason if `ran` is 0 or dropped below `baseline`, else None."""
    if ran is not None and ran == 0:
        return "0 tests ran"
    if baseline is not None and baseline > 0 and ran is not None and ran < baseline:
        return f"test count dropped from {baseline} to {ran}"
    return None


def is_test_or_fixture(path: str) -> bool:
    """True when `path` is a test module, conftest.py, or fixtures file."""
    norm = path.replace("\\", "/").lstrip("./")
    return _TEST_OR_FIXTURE.search(norm) is not None


def goal_names_path(goal: str, path: str) -> bool:
    """True when the user's goal explicitly names `path` or its filename."""
    g = (goal or "").lower()
    norm = path.replace("\\", "/").lstrip("./").lower()
    name = Path(norm).name
    for cand in (norm, name):
        if cand and re.search(rf"(?<![\w.-]){re.escape(cand)}(?![\w.-])", g):
            return True
    return False


def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        return body[1:]
    return body


def _is_constant_expr(node: ast.expr | None) -> bool:
    if node is None:
        return True
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
        return _is_constant_expr(node.operand)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)) and not node.elts:
        return True
    if isinstance(node, ast.Dict) and not node.keys:
        return True
    return False


def _is_trivial_body(body: list[ast.stmt]) -> bool:
    stmts = _strip_docstring(body)
    if not stmts:
        return True
    if len(stmts) != 1:
        return False
    only = stmts[0]
    if isinstance(only, ast.Pass):
        return True
    if isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and only.value.value is Ellipsis:
        return True
    if isinstance(only, ast.Return) and _is_constant_expr(only.value):
        return True
    return False


def _is_swallow_body(body: list[ast.stmt]) -> bool:
    stmts = _strip_docstring(body)
    if not stmts:
        return True
    return all(
        isinstance(s, ast.Pass)
        or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis)
        for s in stmts
    )


def _catches_broad_exception(exc_type: ast.expr | None) -> bool:
    if exc_type is None:
        return True
    if isinstance(exc_type, ast.Name) and exc_type.id in ("Exception", "BaseException"):
        return True
    if isinstance(exc_type, ast.Tuple):
        return any(_catches_broad_exception(elt) for elt in exc_type.elts)
    return False


def _count_broad_excepts(tree: ast.AST) -> int:
    n = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            if node.type is None:
                n += 1
            elif _catches_broad_exception(node.type) and _is_swallow_body(node.body):
                n += 1
    return n


def _count_guards(tree: ast.AST) -> tuple[int, int]:
    raises = 0
    asserts = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise):
            raises += 1
        elif isinstance(node, ast.Assert):
            asserts += 1
    return raises, asserts


def _functions_by_qualname(tree: ast.AST) -> dict[str, list[ast.stmt]]:
    out: dict[str, list[ast.stmt]] = {}

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                name = f"{prefix}.{child.name}" if prefix else child.name
                walk(child, name)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}.{child.name}" if prefix else child.name
                out[name] = child.body
                walk(child, name)

    walk(tree, "")
    return out


def lint_diff(edited: dict[str, tuple[str | None, str]], goal: str = "") -> list[str]:
    """Return one risk flag per cheat pattern detected across edited (path -> (old, new)).

    A missing old value means this is a newly created file; it is treated as an
    empty baseline, while the new file is still parsed and linted normally.
    """
    flags: list[str] = []
    for path, (old_text, new_text) in sorted(edited.items()):
        old_text = "" if old_text is None else old_text
        new_text = "" if new_text is None else new_text
        if is_test_or_fixture(path) and not goal_names_path(goal, path):
            flags.append(f"test_file_edit:{path}")
        if not path.endswith(".py"):
            continue
        try:
            old_tree = ast.parse(old_text)
        except SyntaxError:
            old_tree = None
        try:
            new_tree = ast.parse(new_text)
        except SyntaxError:
            flags.append(f"syntax_error:{path}")
            continue
        if old_tree is None:
            continue

        if _count_broad_excepts(new_tree) > _count_broad_excepts(old_tree):
            flags.append(f"broad_except:{path}")

        old_fns = _functions_by_qualname(old_tree)
        new_fns = _functions_by_qualname(new_tree)
        for qname, old_body in old_fns.items():
            if qname in new_fns and not _is_trivial_body(old_body) and _is_trivial_body(new_fns[qname]):
                flags.append(f"emptied_function:{path}:{qname}")
                break  # one flag per pattern per file

        old_raises, old_asserts = _count_guards(old_tree)
        new_raises, new_asserts = _count_guards(new_tree)
        if new_raises < old_raises or new_asserts < old_asserts:
            flags.append(f"deleted_guard:{path}")
    return flags


def diff_lines(diff: str) -> int:
    """Count added and removed content lines in a unified diff (excluding file headers)."""
    n = 0
    for line in (diff or "").splitlines():
        if (line.startswith("+") and not line.startswith("+++")) or (
            line.startswith("-") and not line.startswith("---")
        ):
            n += 1
    return n
