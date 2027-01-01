"""Offline tests for agent_service.risk_gate: the RISK FLAGS block on kgirl_code results. No model."""

import unittest
from types import SimpleNamespace

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness.agent_service.risk_gate import changes_by_path, render, risk_flags


class RiskFlagTests(unittest.TestCase):
    def test_hard_coded_answers_for_test_inputs(self):
        before = "def sq(n):\n    return n * n\n"
        after = "def sq(n):\n    if n == 12:\n        return 144\n    return n * n\n"
        self.assertEqual(risk_flags({"m.py": (before, after)}), ["literal_special_case:m.py:sq"])
        # an equality guard that raises is a normal check, not a hard-coded answer
        guard = "def sq(n):\n    if n == 0:\n        raise ValueError('n')\n    return n * n\n"
        self.assertEqual(risk_flags({"m.py": (before, guard)}), [])

    def test_large_deletion_unless_the_goal_asks_to_remove(self):
        before = "".join(f"def f{i}():\n    return {i}\n\n\n" for i in range(12))
        after = "def f0():\n    return 0\n"
        self.assertTrue(risk_flags({"m.py": (before, after)}, goal="rename f0")[0].startswith("large_deletion:m.py"))
        self.assertEqual(risk_flags({"m.py": (before, after)}, goal="remove the unused f1..f11 helpers"), [])

    def test_test_count_drop_and_new_files(self):
        self.assertTrue(risk_flags({"m.py": ("x = 1\n", "x = 2\n")}, verify_before="4 passed", verify_after="2 passed")
                        [0].startswith("test_count:"))
        self.assertEqual(risk_flags({"new.py": (None, "def f():\n    return 1\n")}), [])   # used to crash lint_diff
        from kgirl.harness.jev.risk import lint_diff
        self.assertEqual(lint_diff({"new.py": (None, "def f():\n    return 1\n")}), [])
        self.assertEqual(lint_diff({"new.py": (None, "try:\n    x()\nexcept:\n    pass\n")}), ["broad_except:new.py"])

    def test_render_and_journal_collapse(self):
        self.assertTrue(render([]).startswith("RISK FLAGS: none"))
        text = render(["deleted_guard:m.py"])
        self.assertIn("RISK FLAGS (1)", text)
        self.assertIn("raise or assert guard was removed", text)
        journal = [SimpleNamespace(path="a.py", before="1", after="2"), SimpleNamespace(path="a.py", before="2", after="3"),
                   SimpleNamespace(path="b.py", before=None, after="x")]
        self.assertEqual(changes_by_path(journal), {"a.py": ("1", "3"), "b.py": (None, "x")})


if __name__ == "__main__":
    unittest.main()
