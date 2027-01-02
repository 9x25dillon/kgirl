"""Offline tests for the Stage-2 eval runner (temper.run): scripted backends, real oracles, real gate."""
from __future__ import annotations

import unittest

import tests.temper  # noqa: F401  (sys.path)
from kgirl.harness.llm import ScriptedBackend
from kgirl.temper.gate import GateConfig, evaluate
from kgirl.temper.run import SEEDS, TEMPS, run_shadow, run_suite
from kgirl.temper.suite import build_stage2_suite


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = build_stage2_suite()
        cls.ref = {it.text: it.reference for it in cls.items}

    def backend(self, mode):
        def respond(system, messages):
            text = messages[-1].content
            if mode == "gold":
                return self.ref[text]
            if mode == "blocked":
                return "BLOCKED :: cannot proceed"
            return "OPEN 0"
        return ScriptedBackend(respond)

    def test_gold_vs_blocked_pipeline_reaches_gate_accept(self):
        seeds = (SEEDS[0],)
        base = run_suite(self.backend("blocked"), arm="base", artifact="b" * 64, seeds=seeds, log=lambda m: None)
        tuned = run_suite(self.backend("gold"), arm="tuned", artifact="t" * 64, seeds=seeds, log=lambda m: None)
        self.assertEqual(len(base), 240 * 3)
        self.assertEqual(len(tuned), 240 * 3)
        self.assertTrue(all(r["success"] is False for r in base))   # BLOCKED is never a win
        self.assertTrue(all(r["success"] is True for r in tuned))
        self.assertTrue(all(isinstance(r["valid"], bool) and isinstance(r["success"], bool) for r in base + tuned))
        suite = {it.item: it.text for it in self.items}
        train = ["GOAL: unrelated training text about entirely other matters and parsing configs"]
        shadow = [{"item": "s1", "base": "OPEN 1", "tuned": "OPEN 1"}]
        rep = evaluate(base + tuned, GateConfig(), "t" * 64, suite, train, trained=True, shadow=shadow)
        self.assertEqual(rep["verdict"], "ACCEPT", rep["gates"])

    def test_temps_seeds_and_limit_coverage(self):
        rows = run_suite(self.backend("gold"), arm="tuned", artifact="t" * 64,
                         seeds=SEEDS[:2], limit=5, log=lambda m: None)
        self.assertEqual(len(rows), 5 * len(TEMPS) * 2)
        self.assertEqual({r["temperature"] for r in rows}, set(TEMPS))
        self.assertEqual({r["seed"] for r in rows}, set(SEEDS[:2]))
        self.assertEqual({r["item"] for r in rows}, {it.item for it in self.items[:5]})

    def test_chaos_ordering_is_deterministic_per_seed(self):
        a = run_suite(self.backend("gold"), arm="tuned", artifact="t" * 64, seeds=SEEDS[:1], limit=8, log=lambda m: None)
        b = run_suite(self.backend("gold"), arm="tuned", artifact="t" * 64, seeds=SEEDS[:1], limit=8, log=lambda m: None)
        self.assertEqual([r["item"] for r in a], [r["item"] for r in b])

    def test_shadow_records_both_arms(self):
        goals = [{"item": "g1", "text": "GOAL: something unscored"}]
        tuned = ScriptedBackend(lambda system, messages: "OPEN 2")
        rows = run_shadow(self.backend("blocked"), tuned, goals)
        self.assertEqual(rows, [{"item": "g1", "base": "BLOCKED :: cannot proceed", "tuned": "OPEN 2"}])


if __name__ == "__main__":
    unittest.main()
