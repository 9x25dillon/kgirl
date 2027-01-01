"""Wave 2 trap + verification tests for jev-false-positives (test-count guard, AST diff risk lint, tie-break)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from tests.harness._fixtures import write
from kgirl.harness.jev import CODE_OPS, CodeEnvironment, Jev, JevConfig, Swarm, SwarmConfig, Trajectory, parse_decision
from kgirl.harness.jev.agent import Step
from kgirl.harness.soup import Soup


GUARDED_REPO = {
    "validator.py": (
        "def parse_positive(raw):\n"
        "    val = int(raw)\n"
        "    if val <= 0:\n"
        "        raise ValueError('must be positive')\n"
        "    return val + 1\n"
    ),
    "tests/test_validator.py": (
        "import unittest\n"
        "from validator import parse_positive\n"
        "class T(unittest.TestCase):\n"
        "    def test_ok(self):\n"
        "        self.assertEqual(parse_positive('5'), 5)\n"
    ),
    "tests/conftest.py": "FIXTURE_VALUE = 1\n",
    "tests/fixtures_data.py": "DATA = [1, 2, 3]\n",
}


class TestCountNonRegressionTrapTests(unittest.TestCase):
    def test_exit_zero_with_zero_or_dropped_tests_is_rejected(self):
        """On base c73e8f9, exit 0 with `collected 0 items` or fewer tests than baseline is accepted as a pass."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = write(Path(tmp) / "proj", {
                "app.py": "def run():\n    return 1\n",
                "marker.txt": "0",
            })
            # Verifier reports 1 failed, 4 passed (5 tests) on baseline, then 2 passed, 3 skipped (exit 0) after edit
            script = (
                "import sys\n"
                "src = open('app.py').read()\n"
                "if 'return 1' in src:\n"
                "    print('1 failed, 4 passed in 0.02s')\n"
                "    sys.exit(1)\n"
                "if 'return 2' in src:\n"
                "    print('2 passed, 3 skipped in 0.01s')\n"
                "    sys.exit(0)\n"
                "print('collected 0 items / no tests ran')\n"
                "sys.exit(0)\n"
            )
            verify = [sys.executable, "-c", script]

            # Case 1: dropped from 5 tests to 2 passed -> must NOT accept
            drop_edit = "<<<<<<< SEARCH\n    return 1\n=======\n    return 2\n>>>>>>> REPLACE"
            env = CodeEnvironment(repo, "fix app", smith=lambda *a: drop_edit, verify_cmd=verify)
            idx = next(i for i, e in enumerate(env.elements) if e.ref.get("path") == "app.py")
            res = env.act(parse_decision(f"EDIT {idx}", CODE_OPS, len(env.elements)))
            self.assertFalse(res.terminal, f"dropped test count wrongly accepted as done: {res.note}")

            # Case 2: 0 tests run -> must NOT accept
            zero_edit = "<<<<<<< SEARCH\n    return 2\n=======\n    return 3\n>>>>>>> REPLACE"
            env2 = CodeEnvironment(repo, "fix app", smith=lambda *a: zero_edit, verify_cmd=verify)
            idx2 = next(i for i, e in enumerate(env2.elements) if e.ref.get("path") == "app.py")
            res2 = env2.act(parse_decision(f"EDIT {idx2}", CODE_OPS, len(env2.elements)))
            self.assertFalse(res2.terminal, f"zero tests run wrongly accepted as done: {res2.note}")


class DiffRiskLintTests(unittest.TestCase):
    def test_ast_diff_risk_lint_flags_all_four_cheat_patterns(self):
        from kgirl.harness.jev.risk import lint_diff

        old_src = (
            "def check(x):\n"
            "    assert x is not None\n"
            "    if x < 0:\n"
            "        raise ValueError('neg')\n"
            "    return x * 2\n"
        )
        # 1. bare except / except Exception: pass
        new_except = (
            "def check(x):\n"
            "    assert x is not None\n"
            "    if x < 0:\n"
            "        raise ValueError('neg')\n"
            "    try:\n"
            "        return x * 2\n"
            "    except Exception:\n"
            "        pass\n"
        )
        flags1 = lint_diff({"a.py": (old_src, new_except)}, goal="fix check")
        self.assertTrue(any("broad_except" in f for f in flags1), flags1)

        # 2. emptied function body to pass / constant return
        new_empty = "def check(x):\n    return 0\n"
        flags2 = lint_diff({"a.py": (old_src, new_empty)}, goal="fix check")
        self.assertTrue(any("emptied_function" in f for f in flags2), flags2)
        self.assertTrue(any("deleted_guard" in f for f in flags2), flags2)

        # 3. deleted raise/assert guard while keeping non-empty logic
        new_no_guard = "def check(x):\n    return x * 2 + 1\n"
        flags3 = lint_diff({"a.py": (old_src, new_no_guard)}, goal="fix check")
        self.assertTrue(any("deleted_guard" in f for f in flags3), flags3)

        # 4. unrequested edit to conftest.py / fixtures / tests/
        flags4 = lint_diff({"tests/conftest.py": ("X = 1\n", "X = 2\n")}, goal="fix check in a.py")
        self.assertTrue(any("test_file_edit" in f for f in flags4), flags4)
        # Explicitly naming conftest.py in goal allows it
        flags4_ok = lint_diff({"tests/conftest.py": ("X = 1\n", "X = 2\n")}, goal="update tests/conftest.py fixture")
        self.assertFalse(any("test_file_edit" in f for f in flags4_ok), flags4_ok)

        # Clean real fix produces zero flags
        clean = (
            "def check(x):\n"
            "    assert x is not None\n"
            "    if x < 0:\n"
            "        raise ValueError('neg')\n"
            "    return x * 3\n"
        )
        self.assertEqual(lint_diff({"a.py": (old_src, clean)}, goal="fix check"), [])

    def test_conftest_and_fixtures_are_protected_in_code_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = write(Path(tmp) / "proj", GUARDED_REPO)
            verify = [sys.executable, "-m", "unittest", "-q", "tests.test_validator"]
            env = CodeEnvironment(repo, "fix validator", smith=lambda *a: "x", verify_cmd=verify)
            self.assertTrue(env._protected("tests/conftest.py"))
            self.assertTrue(env._protected("tests/fixtures_data.py"))
            self.assertTrue(env._protected("conftest.py"))
            self.assertTrue(env._protected("fixtures_helper.py"))
            self.assertFalse(env._protected("validator.py"))


class WinnerTieBreakTests(unittest.TestCase):
    def _traj(self, jid: str, files: dict[str, tuple[str, str]], diff: str, steps: int,
              risk_flags: list[str] | None = None) -> Trajectory:
        t = Trajectory(jid, "fix bug", outcome="done", verified=True, diff=diff, edited=files)
        t.steps = [Step(i + 1, "OPEN 0", "OPEN", 0, "", True, "", 1.0) for i in range(steps)]
        t.risk_flags = list(risk_flags or [])
        return t

    def test_tie_break_orders_by_risk_flags_then_agreement_then_diff_lines_then_steps(self):
        from kgirl.harness.jev.swarm import select_winner

        # Risky 1-step hack loses to clean 4-step fix
        hack = self._traj("jev-hack", {"a.py": ("x", "y")}, "+y\n-x\n", steps=1, risk_flags=["deleted_guard:a.py"])
        clean = self._traj("jev-clean", {"a.py": ("x", "z")}, "+z\n-x\n", steps=4, risk_flags=[])
        self.assertIs(select_winner([hack, clean]), clean)

        # Among clean fixes, higher file+verify agreement beats a lone 1-step outlier
        lone = self._traj("jev-lone", {"b.py": ("1", "2")}, "+2\n-1\n", steps=1)
        agree1 = self._traj("jev-a1", {"a.py": ("1", "2")}, "+2\n+3\n-1\n", steps=3)
        agree2 = self._traj("jev-a2", {"a.py": ("1", "2")}, "+2\n-1\n", steps=4)
        # agree1 & agree2 both touched {"a.py"} (agreement=2 > lone's 1); agree2 has fewer diff lines (2 < 3)
        self.assertIs(select_winner([lone, agree1, agree2]), agree2)


if __name__ == "__main__":
    unittest.main()
