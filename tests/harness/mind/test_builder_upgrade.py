"""Offline traps for the Wave-2 builder upgrade."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests.harness._fixtures  # noqa: F401
from kgirl.harness.mind import sandbox
from kgirl.harness.mind import builder as builder_module
from kgirl.harness.mind import build_spec as build_spec_module
from kgirl.harness.mind.builder import Builder


class EditFormatTrap(unittest.TestCase):
    def test_correct_edit_survives_wrong_unified_hunk_counts(self):
        search_reply = """```text
<<<<<<< SEARCH
def total(xs):
    return sum(xs)
=======
def total(xs):
    return sum(xs) if xs else 0
>>>>>>> REPLACE
```"""
        bad_count_diff = """```diff
--- a/calc.py
+++ b/calc.py
@@ -1, +1, @@
 def total(xs):
-    return sum(xs)
+    return sum(xs) if xs else 0
```"""

        def llm(system, prompt, max_tokens, temperature):
            return search_reply if "SEARCH/REPLACE" in system else bad_count_diff

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "calc.py"
            target.write_text("def total(xs):\n    return sum(xs)\n")
            result = Builder(llm, n_impl=1, n_suites=0, repair_rounds=0, workers=1).edit(
                "Make total return zero for an empty input.", target
            )
        self.assertEqual(
            result.code,
            "def total(xs):\n    return sum(xs) if xs else 0\n",
            "correct edit was rejected because the unified-diff hunk line counts were wrong",
        )


class SearchReplaceUnitTests(unittest.TestCase):

    def test_whitespace_fallback_is_unique_or_refused(self):
        blocks = [("if ready:\n    go()", "if ready:\n    stop()")]
        patched, why = build_spec_module.apply_search_replace("if  ready:\n\tgo()\n", blocks)
        self.assertEqual((patched, why), ("if ready:\n    stop()\n", ""))
        patched, why = build_spec_module.apply_search_replace("if ready:\n go()\nif ready:\n  go()\n", blocks)
        self.assertIsNone(patched)
        self.assertIn("ambiguous", why)

    def test_leading_thinking_is_removed_before_blocks_are_parsed(self):
        reply = "<think>draft a hunk</think>\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE"
        self.assertEqual(build_spec_module.extract_search_replace(reply), [("x = 1\n", "x = 2\n")])


class OneRunnerPerCandidateTrap(unittest.TestCase):
    def test_build_starts_at_most_one_suite_subprocess_per_candidate(self):
        calls = []

        def fake_run(workdir, mode, timeout):
            calls.append((Path(workdir), mode))
            if mode[0] == "import":
                return {"imported": True, "error": ""}, ""
            if mode[0] == "tests":
                return {"suites": {
                    "test_gen0": {"tests": {"test_gen0:T.test_x": "ok"}, "output": {}, "error": ""},
                    "test_gen1": {"tests": {"test_gen1:T.test_x": "ok"}, "output": {}, "error": ""},
                }}, ""
            name = mode[1]
            return {"tests": {f"{name}:T.test_x": "ok"}, "output": {}, "error": ""}, ""

        suite_calls = 0

        def llm(system, prompt, max_tokens, temperature):
            nonlocal suite_calls
            if "unit tests from a specification" in system:
                suite_calls += 1
                test_name = "test_low" if temperature < 0.5 else "test_high"
                return ("```python\nimport unittest\nfrom solution import answer\nclass T(unittest.TestCase):\n"
                        f" def {test_name}(self): self.assertEqual(answer(), 42)\n```")
            return "```python\ndef answer():\n    return 42\n```"

        with mock.patch.object(sandbox, "_run", side_effect=fake_run):
            result = Builder(llm, n_impl=2, n_suites=2, repair_rounds=0, workers=1).build(
                "Implement answer() returning 42."
            )
        self.assertTrue(result.code)
        suite_processes = [mode for _, mode in calls if mode[0] in {"test", "tests"}]
        self.assertLessEqual(
            len(suite_processes), 2,
            f"expected at most one suite subprocess per candidate, got {len(suite_processes)} for 2 candidates",
        )


class BatchedRunnerUnitTests(unittest.TestCase):

    def test_candidate_trees_are_independent_hardlink_clones(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = sandbox.make_base_sandbox(Path(tmp) / "base", {"helper.py": "VALUE = 1\n"})
            left = sandbox.clone_sandbox(base, Path(tmp) / "left")
            right = sandbox.clone_sandbox(base, Path(tmp) / "right")
            sandbox.write_private(left / "helper.py", "VALUE = 2\n")
            self.assertEqual((right / "helper.py").read_text(), "VALUE = 1\n")

    def test_batched_results_match_the_unbatched_runner(self):
        code = "def double(x):\n    return x * 2\n"
        suites = [
            ("test_a", "import unittest\nfrom solution import double\nclass T(unittest.TestCase):\n def test_ok(self): self.assertEqual(double(2), 4)\n"),
            ("test_b", "import unittest\nfrom solution import double\nclass T(unittest.TestCase):\n def test_bad(self): self.assertEqual(double(2), 5)\n"),
        ]
        expected_passed, expected_failed = set(), {}
        for name, source in suites:
            passed, failed = sandbox.run_suite(code, source, name)
            expected_passed |= passed
            expected_failed.update(failed)
        actual_passed, actual_failed = sandbox.run_suites(code, suites)
        self.assertEqual(actual_passed, expected_passed)
        self.assertEqual(set(actual_failed), set(expected_failed))
        self.assertTrue(all("4 != 5" in text for text in actual_failed.values()))


class CredibleSpecTestsTrap(unittest.TestCase):
    def test_one_candidate_supported_hallucination_cannot_veto_valid_edit(self):
        edit_calls = 0

        def llm(system, prompt, max_tokens, temperature):
            nonlocal edit_calls
            if "unit tests from a specification" in system:
                return """```python
import unittest
from calc import value
class Hallucinated(unittest.TestCase):
    def test_invented_requirement(self): self.assertEqual(value(), 99)
```"""
            edit_calls += 1
            replacement = 2 if temperature == 0.2 else 99
            if "SEARCH/REPLACE" in system:
                return f"""<<<<<<< SEARCH
def value():
    return 1
=======
def value():
    return {replacement}
>>>>>>> REPLACE"""
            return f"""```diff
--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,2 @@
 def value():
-    return 1
+    return {replacement}
```"""

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "calc.py"
            existing = root / "test_calc.py"
            target.write_text("def value():\n    return 1\n")
            existing.write_text("""import unittest
from calc import value
class Existing(unittest.TestCase):
    def test_requested_value(self): self.assertEqual(value(), 2)
""")
            def fake_suite(code, source, name, timeout=20.0, per_test=5.0,
                           module_name="solution", extra_files=None):
                if name.startswith("existing_"):
                    tid = f"{name}:Existing.test_requested_value"
                    return ({tid}, {}) if "return 2" in code else (set(), {tid: "2 != 99"})
                tid = f"{name}:Hallucinated.test_invented_requirement"
                return ({tid}, {}) if "return 99" in code else (set(), {tid: "2 != 99"})

            with mock.patch.object(builder_module, "run_suite", side_effect=fake_suite):
                result = Builder(llm, n_impl=2, n_suites=1, repair_rounds=0, workers=1).edit(
                    "Change value() to return 2.", target, tests=[existing]
                )
        self.assertEqual(
            result.code,
            "def value():\n    return 2\n",
            "a hallucinated generated test passed by only one buggy candidate vetoed the valid edit; "
            f"notes={result.notes!r}, candidates={result.candidates!r}",
        )


if __name__ == "__main__":
    unittest.main()
