"""End-to-end lifecycle tests: WeightBank quantization, morphing, session_evolve, TAULSBackend, and mind.evolve."""

import json
import tempfile
import unittest
from pathlib import Path

import tests.tauls  # noqa: F401  (sys.path)

try:
    import numpy as np
    import torch
    import torch.nn as nn
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


TEXT = ("def mean(xs):\n    return sum(xs) / len(xs)\n\n"
        "def total(xs):\n    out = 0\n    for x in xs:\n        out += x\n    return out\n")


@unittest.skipUnless(HAVE_TORCH, "numpy/torch not installed")
class WeightBankTests(unittest.TestCase):
    def test_int8_and_int4_outlier_roundtrip_including_odd_in_features(self):
        from kgirl.tauls import chaos
        from kgirl.tauls.weight_bank import (
            pack_int4_outlier,
            pack_int8_outlier,
            unpack_int4_outlier,
            unpack_int8_outlier,
        )

        w = (chaos.normal(37 * 45, 0.4123, 1).reshape(37, 45) * 0.05).astype(np.float32)
        w[3, 7] = 1.75
        w[20, 44] = -1.90

        p8 = pack_int8_outlier(w, sigma=3.5, max_frac=0.05)
        r8 = unpack_int8_outlier(p8, w.shape)
        self.assertAlmostEqual(float(r8[3, 7]), 1.75, delta=0.01)
        self.assertAlmostEqual(float(r8[20, 44]), -1.90, delta=0.01)
        self.assertLess(np.linalg.norm(w - r8) / np.linalg.norm(w), 0.03)

        p4 = pack_int4_outlier(w, group_size=16, sigma=3.5, max_frac=0.05)
        r4 = unpack_int4_outlier(p4, w.shape)
        self.assertEqual(r4.shape, w.shape)
        self.assertAlmostEqual(float(r4[3, 7]), 1.75, delta=0.02)
        self.assertLess(np.linalg.norm(w - r4) / np.linalg.norm(w), 0.12)

    def test_low_rank_svd_factorization_and_matrix_linear(self):
        from kgirl.tauls import chaos
        from kgirl.tauls.weight_bank import (
            MatrixLinear,
            QuantPolicy,
            analyze_weight_distribution,
            choose_call_mode,
        )

        a = chaos.normal(64 * 4, 0.51, 1).reshape(64, 4).astype(np.float32)
        b = chaos.normal(4 * 64, 0.51, 2).reshape(4, 64).astype(np.float32)
        w = a @ b

        prof = analyze_weight_distribution(w, energy_target=0.99)
        self.assertLessEqual(prof.rank_energy, 5)
        self.assertLessEqual(prof.low_rank_savings, 0.55)
        pol = QuantPolicy(min_elems=1024)
        self.assertEqual(choose_call_mode(prof, w.shape, pol), "low_rank_svd")

        lin = nn.Linear(64, 64, bias=True)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(w))
            lin.bias.zero_()
        mod, metrics = MatrixLinear.from_linear(lin, "low_rank_svd", pol)
        self.assertLess(metrics["rel_error"], 1e-4)
        self.assertLess(mod.storage_bytes(), lin.weight.numel() * 4)

        x = torch.from_numpy(chaos.normal(3 * 64, 0.61, 3).reshape(3, 64).astype(np.float32))
        self.assertTrue(torch.allclose(lin(x), mod(x), atol=1e-4))
        rebuilt = mod.to_linear()
        self.assertIsInstance(rebuilt, nn.Linear)
        self.assertTrue(rebuilt.weight.requires_grad)

    def test_quantize_save_load_dequantize_and_bank_dedup(self):
        from kgirl.tauls import chaos
        from kgirl.tauls.model import TAULS, TAULSConfig
        from kgirl.tauls.weight_bank import (
            QuantPolicy,
            WeightBank,
            dequantize_model,
            load_packed,
            quantize_model,
            save_packed,
        )

        m = TAULS(TAULSConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4, ctx=32))
        m.eval()
        idx = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)

        with tempfile.TemporaryDirectory() as td:
            bank_path = Path(td) / "weights.db"
            packed_path = Path(td) / "inference.pt"
            with WeightBank(bank_path) as bank:
                s1 = bank.snapshot_dense(m, "s1")
                s2 = bank.snapshot_dense(m, "s2")
                self.assertEqual(s1["digests"], s2["digests"])
                qpol = QuantPolicy(min_elems=256)
                qm, rep = quantize_model(m, qpol, bank=bank, label="q1")
                self.assertGreater(rep["layers_converted"], 0)
                self.assertGreater(rep["compression_ratio"], 1.0)
                self.assertTrue(bank.verify()["ok"])

            save_packed(packed_path, qm, meta={"tokenizer_sha": "abc"})
            loaded, ck = load_packed(packed_path, "cpu")
            self.assertEqual(ck["meta"]["tokenizer_sha"], "abc")
            with torch.no_grad():
                out_q = qm(idx).logits
                out_l = loaded(idx).logits
            self.assertTrue(torch.allclose(out_q, out_l, atol=1e-5))
            toks = loaded.generate([1, 2, 3], 4, sampler=chaos.Sampler(0.5))
            self.assertEqual(len(toks), 4)

            dq = dequantize_model(loaded)
            self.assertFalse(any(type(mod).__name__ == "MatrixLinear" for mod in dq.modules()))


@unittest.skipUnless(HAVE_TORCH, "numpy/torch not installed")
class MorphTests(unittest.TestCase):
    def test_grow_width_and_depth_are_function_preserving(self):
        from kgirl.tauls.model import TAULS, TAULSConfig
        from kgirl.tauls.morph import MorphPolicy, grow_depth, grow_width

        idx = torch.tensor([[1, 5, 9, 13, 17]], dtype=torch.long)
        for two_level in (True, False):
            cfg = TAULSConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4, ctx=32, two_level=two_level)
            m = TAULS(cfg)
            m.eval()
            with torch.no_grad():
                base_logits = m(idx).logits

            gw, rep_w = grow_width(m, policy=MorphPolicy(max_params=10_000_000))
            self.assertTrue(rep_w["changed"])
            self.assertGreater(rep_w["params_after"], rep_w["params_before"])
            gw.eval()
            with torch.no_grad():
                w_logits = gw(idx).logits
            self.assertLess((w_logits - base_logits).abs().max().item(), 1e-4)

            gd, rep_d = grow_depth(gw, add_layers=1, policy=MorphPolicy(max_params=10_000_000))
            self.assertTrue(rep_d["changed"])
            self.assertEqual(gd.cfg.n_layers, 3)
            gd.eval()
            with torch.no_grad():
                d_logits = gd(idx).logits
            self.assertLess((d_logits - base_logits).abs().max().item(), 1e-4)

            reloaded = TAULS(gd.cfg)
            reloaded.load_state_dict(gd.state_dict())

    def test_shrink_width_depth_ranks_and_diagnose(self):
        from kgirl.tauls import chaos
        from kgirl.tauls.model import TAULS, TAULSConfig
        from kgirl.tauls.morph import (
            MorphPolicy,
            diagnose_capacity,
            grow_depth,
            grow_width,
            shrink_depth,
            shrink_ranks,
            shrink_width,
        )

        m = TAULS(TAULSConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4, ctx=32))
        pol = MorphPolicy(min_layers=2, max_layers=6, max_params=10_000_000)
        gw, _ = grow_width(m, policy=pol)
        gd, _ = grow_depth(gw, add_layers=1, policy=pol)

        sw, rep_sw = shrink_width(gd, policy=pol)
        self.assertTrue(rep_sw["changed"])
        self.assertLess(rep_sw["params_after"], rep_sw["params_before"])

        sd, rep_sd = shrink_depth(sw, drop_layers=1, policy=pol)
        self.assertTrue(rep_sd["changed"])
        self.assertEqual(sd.cfg.n_layers, 2)

        with torch.no_grad():
            a = chaos.normal(128 * 2, 0.3, 1).reshape(128, 2).astype(np.float32)
            b = chaos.normal(2 * 64, 0.3, 2).reshape(2, 64).astype(np.float32)
            sd.blocks[0].control.meta.down.weight.copy_(torch.from_numpy((a @ b).T))
        sr, rep_sr = shrink_ranks(sd, energy_keep=0.985, min_elems=1024)
        self.assertTrue(rep_sr["changed"])
        self.assertGreaterEqual(rep_sr["denoised_layers"], 1)

        diag = diagnose_capacity(sr, pol)
        self.assertIn(diag["action"], ("grow_width", "grow_depth", "shrink_width", "shrink_depth", "shrink_ranks", "hold"))


@unittest.skipUnless(HAVE_TORCH, "numpy/torch not installed")
class PromotionAndGateTests(unittest.TestCase):
    def test_point_active_swaps_symlink_and_adopts_a_legacy_folder(self):
        from kgirl.tauls.session_evolve import _adopt_legacy_active, _point_active

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            active = root / "active"
            active.mkdir()
            (active / "model.pt").write_text("old")
            _adopt_legacy_active(active, root / "generations" / "gen_0003")
            self.assertTrue(active.is_symlink())
            self.assertEqual((active / "model.pt").read_text(), "old")
            new = root / "generations" / "gen_0004"
            new.mkdir()
            (new / "model.pt").write_text("new")
            _point_active(active, new)
            self.assertEqual((active / "model.pt").read_text(), "new")
            self.assertFalse((root / ".active.tmp").exists())

    def test_prune_keeps_newest_and_never_the_live_generation(self):
        from kgirl.tauls.session_evolve import _point_active, _prune_generations

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gens = root / "generations"
            for i in range(1, 6):
                (gens / f"gen_{i:04d}").mkdir(parents=True)
            _point_active(root / "active", gens / "gen_0001")          # e.g. a manual rollback to an old one
            _prune_generations(gens, root / "active", keep=2)
            self.assertEqual(sorted(p.name for p in gens.iterdir()), ["gen_0001", "gen_0004", "gen_0005"])

    def test_promotion_needs_an_accepted_change_or_no_live_model(self):
        from kgirl.tauls.session_evolve import SessionEvolveReport, _promotion_decision

        def rep(**kw):
            return SessionEvolveReport(generation=2, state_dir="x", baseline_nll=3.6, final_inference_nll=3.59, **kw)

        self.assertTrue(_promotion_decision(rep(), had_active=False)[0])                 # bootstrap
        self.assertFalse(_promotion_decision(rep(), had_active=True)[0])                 # requantized, nothing learned
        self.assertTrue(_promotion_decision(rep(distil_rounds_accepted=1), had_active=True)[0])
        self.assertTrue(_promotion_decision(rep(morph={"accepted": True}), had_active=True)[0])
        nan = SessionEvolveReport(generation=2, state_dir="x", distil_rounds_accepted=1, final_inference_nll=float("nan"))
        self.assertFalse(_promotion_decision(nan, had_active=True)[0])
        self.assertTrue(_promotion_decision(nan, had_active=False)[0])                   # NaN bootstrap: caller decides

    def test_shrink_budget_counts_only_accepted_shrinks(self):
        from kgirl.tauls.session_evolve import _shrink_spent

        history = [{"morph": {"accepted": True, "shrink_cost": 0.02}},
                   {"morph": {"accepted": False, "shrink_cost": 0.5}},
                   {"morph": {"accepted": True, "action": "grow_width"}},
                   {"morph": {"accepted": True, "shrink_cost": 0.015}}, {}]
        self.assertAlmostEqual(_shrink_spent(history), 0.035)

    def test_packed_checkpoint_loads_with_weights_only(self):
        from kgirl.tauls.model import TAULS, TAULSConfig
        from kgirl.tauls.weight_bank import QuantPolicy, load_packed, quantize_model, save_packed

        model = TAULS(TAULSConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=2, ctx=16))
        qmodel, _ = quantize_model(model, QuantPolicy(min_elems=64))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "inference.pt"
            save_packed(p, qmodel, meta={"ratio": np.float64(5.2), "modes": {"int8_outlier": np.int64(2)}})
            torch.load(p, map_location="cpu", weights_only=True)   # raises if anything needs unsafe pickle
            loaded, ck = load_packed(p)
            self.assertEqual(ck["meta"]["ratio"], 5.2)
            x = torch.zeros(1, 4, dtype=torch.long)
            logits = lambda m: m.eval()(x).logits
            with torch.no_grad():
                self.assertTrue(torch.allclose(logits(loaded), logits(qmodel), atol=1e-5))


@unittest.skipUnless(HAVE_TORCH, "numpy/torch not installed")
class SessionEvolveTests(unittest.TestCase):
    def _seed_workspace(self, d: Path):
        from kgirl.harness.mind.conversations import ConversationStore
        from kgirl.harness.soup import Soup

        repo = d / "repo"
        repo.mkdir(parents=True, exist_ok=True)
        for i in range(10):
            (repo / f"mod_{i}.py").write_text(f"# mod {i}\n" + TEXT * (3 + i % 3), encoding="utf-8")

        store = ConversationStore(d / "conversations.db")
        cid = store.new("test session")
        store.append(cid, "user", "write a mean helper")
        ans = store.append(cid, "assistant", "def mean(xs): return sum(xs) / len(xs)")   # non-partial = the answer
        store.set_meta(ans, feedback={"verdict": "positive", "source": "command", "weight": 1.0})

        soup = Soup(d / "soup.db")
        fid = soup.add(
            "add total helper",
            kind="trajectory",
            source="build",
            data=json.dumps({
                "goal": "add total helper",
                "files": ["mod_0.py"],
                "diff": "+def total(xs): return sum(xs)",
            }),
        )
        soup.set_status(fid, "active", "test active")
        return repo, store, soup

    def test_data_iter_sft_handles_diff_chat_and_role_formats(self):
        from kgirl.tauls.data import iter_sft

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sft.jsonl"
            p.write_text("\n".join([
                json.dumps({"instruction": "fix a", "context": "a.py", "output": "+pass"}),
                json.dumps({"system": "sys", "messages": [{"role": "user", "content": "hi"},
                                                          {"role": "assistant", "content": "hello"}]}),
                json.dumps({"system": "jev", "prompt": "step1", "completion": "OPEN a.py"}),
            ]) + "\n", encoding="utf-8")
            docs = list(iter_sft(p))
            self.assertEqual(len(docs), 3)
            self.assertIn("<|assistant|>+pass", docs[0].text)
            self.assertIn("<|system|>sys", docs[1].text)
            self.assertIn("<|assistant|>OPEN a.py", docs[2].text)

    def test_end_to_end_lifecycle_backend_and_mind_evolve(self):
        from kgirl.harness.llm.base import Message
        from kgirl.harness.llm.tauls_backend import TAULSBackend
        from kgirl.harness.mind.evolve import evolve, preview
        from kgirl.harness.soup import Curator
        from kgirl.tauls.session_evolve import SessionEvolveConfig, run_session_evolve
        from kgirl.tauls.weight_bank import WeightBank

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            repo, store, soup = self._seed_workspace(d)
            state_dir = d / "lifecycle"

            cfg1 = SessionEvolveConfig(
                state_dir=str(state_dir),
                roots=[str(repo)],
                preset="tiny",
                model_set={"ctx": 32},
                vocab_size=320,
                val_permille=200,
                device="cpu",
                warmup_steps=6,
                distil_rounds=1,
                distil_steps=4,
                memory_tokens=512,
                eval_tokens=512,
                batch=4,
                distil_positions=32,
                memory_cfg={"rank": 16, "branching": 4, "max_depth": 2, "min_leaf": 8},
                morph_action="grow_width",
                morph_recovery_steps=4,
                min_morph_gain=-10.0,
                quant_policy={"min_elems": 256},
                max_quant_nll_delta=5.0,
                rebuild_holo_store=False,
            )
            rep1 = run_session_evolve(cfg1, soup=soup, store=store, log=lambda *a: None)
            self.assertEqual(rep1.generation, 1)
            self.assertGreaterEqual(rep1.sft_rows, 2)
            self.assertTrue(rep1.morph["accepted"])
            self.assertTrue((state_dir / "active" / "model.pt").exists())
            self.assertTrue((state_dir / "active" / "inference.pt").exists())
            self.assertTrue((state_dir / "active" / "memory.npz").exists())
            self.assertTrue((state_dir / "active" / "tokenizer.json").exists())
            self.assertTrue((state_dir / "active").is_symlink())
            self.assertEqual((state_dir / "active").resolve().name, "gen_0001")
            self.assertIn("val_nll_control", rep1.morph)          # growth was judged against a same-training control
            with WeightBank(state_dir / "weights.db") as bank:
                self.assertTrue(bank.verify()["ok"])

            # Generation 2: impossible morph gain rejects and rolls back cleanly
            cfg2 = SessionEvolveConfig(
                state_dir=str(state_dir),
                roots=[str(repo)],
                preset="tiny",
                model_set={"ctx": 32},
                vocab_size=320,
                val_permille=200,
                device="cpu",
                distil_rounds=1,
                distil_steps=3,
                memory_tokens=512,
                eval_tokens=512,
                batch=4,
                distil_positions=32,
                memory_cfg={"rank": 16, "branching": 4, "max_depth": 2, "min_leaf": 8},
                morph_action="grow_depth",
                morph_recovery_steps=2,
                min_morph_gain=100.0,
                quant_policy={"min_elems": 256},
                max_quant_nll_delta=5.0,
                rebuild_holo_store=False,
            )
            rep2 = run_session_evolve(cfg2, soup=soup, store=store, log=lambda *a: None)
            self.assertEqual(rep2.generation, 2)
            self.assertFalse(rep2.morph["accepted"])
            self.assertEqual((state_dir / "active").resolve().name, "gen_0002")
            self.assertTrue((state_dir / "generations" / "gen_0001" / "model.pt").exists())   # kept for rollback

            # Dry run changes nothing
            dry_rep = run_session_evolve(SessionEvolveConfig(state_dir=str(state_dir), dry_run=True),
                                         soup=soup, store=store, log=lambda *a: None)
            self.assertTrue(dry_rep.dry_run)
            self.assertEqual(dry_rep.generation, 3)
            self.assertIn("generation 3 next", dry_rep.render())

            # Self-hosted backend inference
            backend = TAULSBackend(state_dir / "active", device="cpu")
            self.assertTrue(backend.available())
            comp = backend.complete("be concise", [Message("user", "def ")], max_tokens=8, temperature=0.0)
            self.assertEqual(comp.backend, "tauls")
            self.assertLessEqual(comp.output_tokens, 8)
            usage = {}
            chunks = list(backend.stream("be concise", [Message("user", "def ")], max_tokens=6,
                                         temperature=0.0, usage=usage))
            self.assertEqual("".join(chunks), comp.text if len(chunks) == 0 else "".join(chunks))
            self.assertIn("output_tokens", usage)

            # mind.evolve + preview integration
            curator = Curator(soup)
            stub_llm = lambda sys, prompt, mx, temp, **kw: json.dumps({
                "summary": "Worked on mean helper", "title": "mean helper", "threads": [],
                "commitments": [], "closed": [], "tags": ["python"], "facts": [], "preferences": [],
                "lessons": [], "mistakes": [], "feedback": {},
            })
            prev = preview(soup, curator, store, llm_config=cfg2)
            self.assertIsNotNone(prev.llm_evolution)
            ev = evolve(stub_llm, soup, curator, store, forge_skills=False, llm_config=cfg2)
            self.assertEqual(ev.llm_evolution["generation"], 3)
            soup.close()
            store.close()
