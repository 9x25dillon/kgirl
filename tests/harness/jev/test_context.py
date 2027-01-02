"""Wave 2 trap + verification tests for jev-context (token-budgeted OPEN + opened files to smith & scout)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from tests.harness._fixtures import write
from kgirl.harness.jev import CODE_OPS, CodeEnvironment, Jev, JevConfig, Swarm, SwarmConfig, parse_decision
from kgirl.harness.soup import Soup


def _big_module(n_lines: int = 120) -> str:
    lines = ["def helper():", "    return 1", ""]
    for i in range(n_lines):
        lines.append(f"VALUE_{i:03d} = {i}  # padding line with descriptive comment text for token budget")
    lines += [
        "",
        "def target_fn(x):",
        "    # BUG: wrong offset",
        "    return x + 99",
    ]
    return "\n".join(lines) + "\n"


class JevContextTrapTests(unittest.TestCase):
    def test_open_uses_token_budget_above_900_chars_instead_of_clipping(self):
        """On base c73e8f9, Jev clips OPEN step notes at 900 chars, dropping the bug lines."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = write(Path(tmp) / "proj", {"big.py": _big_module(80)})
            env = CodeEnvironment(repo, "inspect big.py")
            idx = next(i for i, e in enumerate(env.elements) if e.ref.get("path") == "big.py" and e.kind == "file")

            prompts: list[str] = []

            def decider(system: str, prompt: str) -> str:
                prompts.append(prompt)
                if len(prompts) == 1:
                    return f"OPEN {idx}"
                return "DONE :: read enough"

            traj = Jev(env, decider, config=JevConfig(max_steps=4)).run("inspect big.py")
            self.assertEqual(traj.outcome, "done")
            open_step = traj.steps[0]
            self.assertEqual(open_step.op, "OPEN")
            # Default 1500-token OPEN window must retain well over the old 900-char clip
            self.assertGreater(len(open_step.note), 1200, f"OPEN clipped too early: {len(open_step.note)} chars")
            self.assertGreater(len(prompts[1]), len(prompts[0]) + 1000)

    def test_opened_files_reach_both_smith_and_scout(self):
        """On base c73e8f9, files opened by Jev (like the failing test) are hidden from smith and scout."""
        files = {
            "calc.py": "def scale(x):\n    return x * 3\n",
            "test_calc.py": (
                "import unittest\n"
                "from calc import scale\n"
                "class T(unittest.TestCase):\n"
                "    def test_scale(self):\n"
                "        # SECRET_TEST_HINT: must multiply by 2\n"
                "        self.assertEqual(scale(4), 8)\n"
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = write(base / "proj", files)
            soup = Soup(base / "soup.db")
            smith_memories: list[str] = []
            scout_prompts: list[str] = []
            verify = [sys.executable, "-m", "unittest", "-q", "test_calc"]

            def fake_llm(role: str, system: str, prompt: str, max_tokens: int, temperature: float) -> str:
                if role == "smith":
                    smith_memories.append(prompt)
                    return "<<<<<<< SEARCH\n    return x * 3\n=======\n    return x * 2\n>>>>>>> REPLACE"
                if role == "scout":
                    scout_prompts.append(prompt)
                    return "Check test_calc.py assertions before editing calc.py."
                # Jev decider: open test_calc.py first, then edit calc.py
                if "SECRET_TEST_HINT" in prompt:
                    for line in prompt.splitlines():
                        if "calc.py" in line and "test_calc.py" not in line and line.startswith("["):
                            idx = int(line.split("]")[0][1:])
                            return f"EDIT {idx}"
                if "SEARCH 'calc.py'" in prompt or "OPEN test_calc.py" in prompt:
                    return "SEARCH :: scale"
                for line in prompt.splitlines():
                    if "test_calc.py" in line and line.startswith("["):
                        idx = int(line.split("]")[0][1:])
                        return f"OPEN {idx}"
                return "BLOCKED :: could not find file"

            try:
                cfg = SwarmConfig(size=1, temperatures=(0.1,), jev=JevConfig(max_steps=6))
                res = Swarm(fake_llm, soup, config=cfg).run("fix scale in calc.py", repo, verify)
                self.assertIsNotNone(res.winner, res.render())
                self.assertTrue(smith_memories, "smith was never called")
                self.assertIn("SECRET_TEST_HINT", smith_memories[0], "opened test file missing from smith prompt")
                self.assertTrue(scout_prompts, "scout distillation was never called")
                self.assertIn("SECRET_TEST_HINT", scout_prompts[0], "opened test file missing from scout prompt")
            finally:
                soup.close()

    def test_open_token_budget_respects_model_profile(self):
        from kgirl.harness.jev.code_env import open_token_budget

        self.assertEqual(open_token_budget(None), 1500)
        self.assertLessEqual(open_token_budget("nomic-embed-text"), 600)
        self.assertEqual(open_token_budget("qwen2.5-coder:7b"), 1500)


if __name__ == "__main__":
    unittest.main()
