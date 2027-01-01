"""Regression tests for the 4 Stage-2 swap fixes and 3 Stage-B HRM/budget fixes."""
from __future__ import annotations

import ast
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import tests.temper  # noqa: F401  (puts src on sys.path)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kgirl.harness.jev.ops import parse_decision
from kgirl.harness.llm import ScriptedBackend
from kgirl.temper.gate import GateConfig, evaluate, leaks
from kgirl.temper.run import (
    SEEDS,
    TieredJevBackend,
    build_jev_shadow_goals,
    canonicalize_shadow_decision,
    run_shadow,
    run_suite,
)
from kgirl.temper.suite import SUITE_OPS, build_stage2_suite
from scripts.build_stage2_sft import generate_stage2_sft_rows, verify_zero_leakage
from scripts.tauls_study_2x2 import compute_step_budget, train_overrides_for_preset

try:
    import numpy as np
    import torch
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


class Stage2AndHrmFixTests(unittest.TestCase):
    def test_stage2_sft_generator_zero_leakage_and_valid_completions(self):
        rows = generate_stage2_sft_rows(count_per_family=20)
        self.assertEqual(len(rows), 120)
        audit = verify_zero_leakage(rows)
        self.assertTrue(audit["ok"])
        self.assertEqual(audit["leaks"], 0)

        for r in rows:
            comp = r["completion"]
            if r["family"] == "smith_repair":
                tree = ast.parse(comp)
                fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
                self.assertEqual(len(fns), 1)
            else:
                dec = parse_decision(comp, SUITE_OPS, 4)
                self.assertNotEqual(dec.op, "BLOCKED")

    def test_jev_shadow_canonicalization_and_tiered_backend_reaches_accept(self):
        goals = build_jev_shadow_goals(count=24)
        self.assertEqual(len(goals), 24)
        suite_map = {it.item: it.text for it in build_stage2_suite()}
        self.assertEqual(leaks(suite_map, [g["text"] for g in goals]), [])

        self.assertEqual(
            canonicalize_shadow_decision("DONE :: verified 18 tests\n"),
            canonicalize_shadow_decision("DONE :: all checks green"),
        )
        self.assertEqual(canonicalize_shadow_decision("OPEN 2\n"), "OPEN 2")
        self.assertNotEqual(canonicalize_shadow_decision("OPEN 2"), canonicalize_shadow_decision("EDIT 2"))
        self.assertTrue(canonicalize_shadow_decision("not a valid op").startswith("INVALID:"))

        items = build_stage2_suite()
        ref = {it.text: it.reference for it in items}
        jev_calls, smith_calls = [], []

        def jev_fn(system, messages):
            txt = messages[-1].content
            jev_calls.append(txt)
            return ref.get(txt, "RUN")

        def smith_fn(system, messages):
            txt = messages[-1].content
            smith_calls.append(txt)
            return ref.get(txt, "RUN")

        tiered = TieredJevBackend(ScriptedBackend(jev_fn), ScriptedBackend(smith_fn))
        base = ScriptedBackend(lambda s, m: "OPEN 0" if "DECIDE ONE OP:" in m[-1].content else ref.get(m[-1].content, "RUN"))

        rb = run_suite(base, arm="base", artifact="b" * 64, seeds=(SEEDS[0],), log=lambda m: None)
        rt = run_suite(tiered, arm="tuned", artifact="a" * 64, seeds=(SEEDS[0],), log=lambda m: None)
        self.assertEqual(len(jev_calls), 160 * 3)
        self.assertEqual(len(smith_calls), 80 * 3)

        # Canonical shadow comparison when both models emit equivalent Jev ops on shadow states
        same_op = ScriptedBackend(lambda s, m: "RUN\n")
        same_op_2 = ScriptedBackend(lambda s, m: "  RUN  ")
        sh = run_shadow(same_op, same_op_2, goals, canonicalize=True)
        rep = evaluate(rb + rt, GateConfig(), "a" * 64, suite_map, ["unrelated train doc"], trained=True, shadow=sh)
        self.assertEqual(rep["verdict"], "ACCEPT", rep["gates"])

    def test_study2x2_accum_step_budget_and_hrm_overrides(self):
        steps, actual = compute_step_budget(29_000_000, batch=16, accum=4, ctx=512)
        self.assertEqual(steps, 885)
        self.assertEqual(actual, 885 * 32_768)

        leg_steps, leg_actual = compute_step_budget(29_000_000, batch=16, accum=4, ctx=512, match_legacy_steps=3540)
        self.assertEqual((leg_steps, leg_actual), (3540, 3540 * 32_768))

        if HAVE_TORCH:
            from kgirl.tauls.model import PRESETS
            flat_ov = train_overrides_for_preset(PRESETS["small"], 885, 0.4123, 16, 4)
            hrm_ov = train_overrides_for_preset(PRESETS["small-hrm-tauls"], 885, 0.4123, 16, 4)
            self.assertNotIn("lr=0.00025", flat_ov)
            self.assertIn("lr=0.00025", hrm_ov)
            self.assertIn("eval_every=250", hrm_ov)

    @unittest.skipUnless(HAVE_TORCH, "torch not installed")
    def test_prompt_preserved_when_max_new_approaches_ctx_and_hrm_scaled(self):
        from kgirl.tauls import chaos
        from kgirl.tauls.holo import HoloMemory, MemoryConfig
        from kgirl.tauls.improve import generate_with_memory
        from kgirl.tauls.model import PRESETS, TAULS

        cfg = replace(PRESETS["tiny"], vocab_size=256, ctx=64)
        m = TAULS(cfg).eval()
        # Two 40-token prompts identical only on the final token [7], differing on tokens 0..38
        p_a = [((i * 3 + 1) % 200) + 10 for i in range(39)] + [7]
        p_b = [((i * 11 + 5) % 200) + 10 for i in range(39)] + [7]

        # Scale weights past tied-embedding identity dominance so greedy/sampled decoding reflects prefix context
        with torch.no_grad():
            for p in m.blocks.parameters():
                if p.dim() >= 2:
                    p.mul_(8.0)

        # With max_new=63 (= ctx - 1), old code kept only prompt[-1:] == [7] (emitting 63 identical tokens);
        # fixed code preserves all 40 prompt tokens (emitting 64 - 40 = 24 prefix-conditioned tokens).
        out_a = m.generate(p_a, max_new=63, temperature=0.8, sampler=chaos.Sampler(0.3))
        out_b = m.generate(p_b, max_new=63, temperature=0.8, sampler=chaos.Sampler(0.3))
        self.assertNotEqual(out_a, out_b)
        self.assertEqual(len(out_a), 64 - 40)

        # Same guarantee for generate_with_memory
        mem = HoloMemory(cfg.d_model, cfg.vocab_size, MemoryConfig(max_depth=1, branching=4, rank=16))
        z = np.zeros((32, cfg.d_model), dtype=np.float32)
        y = np.arange(32, dtype=np.int64) % cfg.vocab_size
        mem.build(mem.project(z), y)
        m_a = generate_with_memory(m, mem, {"prior": 0.1, "temp": 1.0}, p_a, max_new=63, temperature=0.8, sampler=chaos.Sampler(0.3))
        m_b = generate_with_memory(m, mem, {"prior": 0.1, "temp": 1.0}, p_b, max_new=63, temperature=0.8, sampler=chaos.Sampler(0.3))
        self.assertNotEqual(m_a, m_b)
        self.assertEqual(len(m_a), 64 - 40)

        # HRM residual output init scales with 20 scheduled block applications (< flat 6-layer std)
        flat = TAULS(replace(PRESETS["tiny-baseline"], vocab_size=256, n_layers=6))
        hrm = TAULS(replace(PRESETS["tiny-baseline"], vocab_size=256, n_layers=6, h_layers=2, h_cycles=2, l_cycles=2))
        self.assertLess(float(hrm.blocks[0].attn.out.weight.std()), float(flat.blocks[0].attn.out.weight.std()) * 0.65)

        # Incremental KV cache stays exact under variance-scaled HRM recurrence
        idx = torch.tensor([[(5 * i + 2) % 256 for i in range(24)]])
        with torch.no_grad():
            full = hrm(idx).logits
            cache = hrm.new_cache()
            parts = [hrm(idx[:, :10], cache=cache).logits] + [hrm(idx[:, t:t + 1], cache=cache).logits for t in range(10, 24)]
            self.assertLess(float((torch.cat(parts, 1) - full).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
