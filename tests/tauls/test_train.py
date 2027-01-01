import json
import math
import tempfile
import unittest
from pathlib import Path

import tests.tauls  # noqa: F401  (sys.path)

try:
    import numpy  # noqa: F401  (required by kgirl.tauls.data)
    import torch
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

TEXT = ("def mean(xs):\n    return sum(xs) / len(xs)\n\n"
        "def total(xs):\n    out = 0\n    for x in xs:\n        out += x\n    return out\n")


def corpus(d: Path):
    from kgirl.tauls.data import build, iter_documents
    from kgirl.tauls.tokenizer import train
    root = d / "repo"
    root.mkdir()
    for i in range(12):
        (root / f"m{i}.py").write_text(f"# module {i}\n" + TEXT * (3 + i % 3))
    tok = train((x.framed() for x in iter_documents([root])), 320)
    build([root], tok, d / "data", val_permille=200, log=lambda *a: None)
    return tok


def cfg(d: Path, out: str, **kw):
    from kgirl.tauls.train import TrainConfig
    base = dict(data=str(d / "data"), out=str(d / out), preset="tiny", model={"ctx": 32}, batch=8, accum=2,
                steps=40, lr=3e-3, min_lr=3e-4, warmup=5, eval_every=20, save_every=20, log_every=10,
                eval_tokens=4096, guard_warmup=5, device="cpu")
    base.update(kw)
    return TrainConfig.from_dict(base)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TrainTests(unittest.TestCase):
    def test_learns_resumes_exactly_and_generates(self):
        from kgirl.tauls import chaos
        from kgirl.tauls.train import load_model, train
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tok = corpus(d)
            quiet = lambda *a: None  # noqa: E731
            full = train(cfg(d, "a"), log=quiet)
            self.assertEqual(full["step"], 40)
            events = [json.loads(line) for line in (d / "a" / "metrics.jsonl").read_text().splitlines()]
            losses = [e["loss"] for e in events if e["event"] == "train"]
            self.assertLess(losses[-1], losses[0] * 0.8)
            self.assertTrue(math.isfinite(full["last_eval"]["bpb"]))
            self.assertIn("tauls", next(e for e in events if e["event"] == "train"))
            self.assertTrue((d / "a" / "best.pt").exists())

            train(cfg(d, "b", stop_at=13), log=quiet)                # interrupted session
            res = train(cfg(d, "b"), resume=True, log=quiet)         # resumed to the end
            self.assertEqual(res["step"], 40)
            a = torch.load(d / "a" / "latest.pt", weights_only=False)
            b = torch.load(d / "b" / "latest.pt", weights_only=False)
            for k in a["model"]:
                self.assertTrue(torch.equal(a["model"][k], b["model"][k]), k)
            self.assertEqual(a["guard"], b["guard"])

            m, ck = load_model(d / "a" / "latest.pt")
            self.assertEqual(ck["tokenizer_sha"], tok.sha)
            out = m.generate(tok.encode("def "), 20, sampler=chaos.Sampler(0.5))
            self.assertIsInstance(tok.decode(out), str)

    def test_hierarchical_preset_trains(self):
        from kgirl.tauls.train import train
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            corpus(d)
            res = train(cfg(d, "h", preset="tiny-hrm", steps=12, eval_every=12, save_every=100,
                            model={"ctx": 32, "loss": "stablemax"}), log=lambda *a: None)
            self.assertEqual(res["step"], 12)
            self.assertTrue(math.isfinite(res["last_eval"]["loss"]))

    def test_opt_in_lgd_lr_training(self):
        from kgirl.tauls.train import train
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            corpus(d)
            res = train(cfg(d, "lgd", steps=2, eval_every=2, save_every=100, log_every=1,
                            lgd_lr=True, lgd_lr_config={"span_max": 4, "max_draws": 128}),
                        log=lambda *a: None)
            self.assertEqual(res["step"], 2)
            events = [json.loads(line) for line in (d / "lgd" / "metrics.jsonl").read_text().splitlines()]
            train_event = next(e for e in events if e["event"] == "train")
            self.assertIn("lgd_lr", train_event)
            self.assertTrue(math.isfinite(train_event["lgd_lr"]["loss"]))

    def test_resume_switching_into_lgd_lr_resets_guard(self):
        from kgirl.tauls.train import train
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            corpus(d)
            quiet = lambda *a: None  # noqa: E731
            train(cfg(d, "switch", steps=3, eval_every=100, save_every=100, log_every=1, stability=False), log=quiet)
            res = train(
                cfg(d, "switch", steps=5, eval_every=5, save_every=100, log_every=1, stability=False,
                    lgd_lr=True, lgd_lr_config={"span_max": 4, "max_draws": 128}),
                resume=True,
                log=quiet,
            )
            self.assertEqual(res["step"], 5)
            ck = torch.load(d / "switch" / "latest.pt", map_location="cpu", weights_only=True)
            self.assertTrue(ck["train_config"]["lgd_lr"])
            self.assertEqual(ck["guard"]["seen"], 2)


class GuardTests(unittest.TestCase):
    def test_coherence_thresholds(self):
        if not HAVE_TORCH:
            self.skipTest("torch not installed")
        from kgirl.tauls.train import CoherenceGuard
        g = CoherenceGuard(beta=0.9, warmup=5)
        for _ in range(5):
            state, _ = g.decide(1.0, 2.0)
            self.assertEqual(state, "STABLE")
            g.absorb(state, 1.0)
        self.assertEqual(g.decide(1.0, 2.0)[0], "HIGH")
        self.assertEqual(g.decide(1.6, 2.0)[0], "STABLE")      # κ ≈ 0.62
        self.assertEqual(g.decide(3.0, 2.0)[0], "LOW")         # κ ≈ 0.33
        self.assertEqual(g.decide(10.0, 2.0)[0], "CRITICAL")   # κ = 0.1
        self.assertEqual(g.decide(float("nan"), 2.0)[0], "CRITICAL")
        self.assertEqual(g.decide(1.0, float("inf"))[0], "CRITICAL")
        ema = g.ema
        g.absorb("CRITICAL", 10.0)                             # a spike never raises its own threshold
        self.assertEqual((g.ema, g.skips, g.run), (ema, 1, 1))


class KFPGuardTests(unittest.TestCase):
    def test_kfp_guard_bounds_both_feedback_summaries(self):
        from kgirl.tauls.train import _is_kfp_fluct_unhealthy

        self.assertFalse(_is_kfp_fluct_unhealthy({"kfp_fluct": 2.0, "final_kfp_fluct": 4.0}, 4.0))
        self.assertTrue(_is_kfp_fluct_unhealthy({"kfp_fluct": 65.0}, 64.0))
        self.assertTrue(_is_kfp_fluct_unhealthy({"final_kfp_fluct": float("inf")}, 64.0))
        self.assertFalse(_is_kfp_fluct_unhealthy({}, 64.0))

    def test_kfp_guard_rejects_invalid_bound(self):
        from kgirl.tauls.train import _is_kfp_fluct_unhealthy

        with self.assertRaises(ValueError):
            _is_kfp_fluct_unhealthy({}, 0.0)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class ThermalCadenceTests(unittest.TestCase):
    def test_thermal_probes_are_independent_of_log_cadence(self):
        from kgirl.tauls.train import train

        class CountingGuard:
            def __init__(self) -> None:
                self.phases: list[str] = []
                self.last_reading = None

            def check(self, phase: str = "") -> None:
                self.phases.append(phase)

            def provenance(self) -> dict:
                return {"samples": len(self.phases)}

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            corpus(d)
            guard = CountingGuard()
            train(
                cfg(d, "thermal", steps=4, eval_every=100, save_every=100, log_every=100,
                    thermal_check_every=2, stability=False),
                log=lambda *a: None,
                thermal_guard_obj=guard,
            )
            self.assertEqual(guard.phases, ["train_init", "step:2", "step:4"])


if __name__ == "__main__":
    unittest.main()
