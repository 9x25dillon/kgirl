"""Wave 2 trap + verification tests for jev-tracebacks (pytest path.py:LINE: parsing)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from tests.harness._fixtures import write
from kgirl.harness.jev import CodeEnvironment


PYTEST_STYLE_REPO = {
    "src/mathops.py": (
        "def add(a, b):\n"
        "    return a + b\n"
        "\n"
        "def compute_ratio(num, den):\n"
        "    scale = 2\n"
        "    return num / (den + scale)\n"
    ),
    "tests/test_mathops.py": (
        "from src.mathops import compute_ratio\n"
        "\n"
        "def test_ratio():\n"
        "    assert compute_ratio(10, 2) == 5\n"
    ),
}


class PytestTracebackTrapTests(unittest.TestCase):
    def test_pytest_short_traceback_seeds_source_and_test_open_targets(self):
        """Real pytest -q / --tb=short output uses `path.py:LINE:` (not `File "...", line N`).
        On base c73e8f9, _reproduce() finds nothing and env.elements[0] has no failure target."""
        pytest_output = (
            "F                                                                        [100%]\n"
            "=================================== FAILURES ===================================\n"
            "__________________________________ test_ratio __________________________________\n"
            "tests/test_mathops.py:4: in test_ratio\n"
            "    assert compute_ratio(10, 2) == 5\n"
            "src/mathops.py:6: in compute_ratio\n"
            "    return num / (den + scale)\n"
            "E   AssertionError: assert 2.5 == 5\n"
            "=========================== short test summary info ============================\n"
            "FAILED tests/test_mathops.py::test_ratio - AssertionError: assert 2.5 == 5\n"
            "1 failed in 0.03s\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = write(Path(tmp) / "proj", PYTEST_STYLE_REPO)
            fake_pytest = [sys.executable, "-c", f"import sys; print({pytest_output!r}); sys.exit(1)"]
            env = CodeEnvironment(repo, "fix failing ratio test", verify_cmd=fake_pytest)
            self.assertTrue(
                env.elements and env.elements[0].label.startswith("src/mathops.py:6"),
                f"expected src/mathops.py:6 at top of table, got {[e.label for e in env.elements[:4]]}",
            )
            self.assertEqual(env.elements[0].ref["path"], "src/mathops.py")
            self.assertLessEqual(env.elements[0].ref["line"], 6)
            self.assertGreaterEqual(env.elements[0].ref["end"], 6)
            # Test frame should also appear as a secondary failure target after source files
            labels = [e.label for e in env.elements]
            self.assertTrue(
                any(lbl.startswith("tests/test_mathops.py:4") for lbl in labels),
                f"expected tests/test_mathops.py:4 in table, got {labels[:5]}",
            )


if __name__ == "__main__":
    unittest.main()
