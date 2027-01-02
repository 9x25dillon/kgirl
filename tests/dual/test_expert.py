from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from kgirl.dual import expert as module
from kgirl.dual.config import DualConfig
from kgirl.dual.expert import Expert


def verdict(**failed):
    gates = {g: {"pass": g not in failed} for g in ("G0", "G1", "G2", "G3", "G4")}
    gates["G2"] |= {"base": 0.2, "tuned": 0.6, "p": 0.001}
    gates["G3"]["families"] = {"jev_open": {"delta": 0.4}}
    gates["G4"]["rho"] = 0.1
    return {"verdict": "REJECT" if failed else "ACCEPT", "gates": gates}


class ExpertTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = DualConfig(home=Path(tmp.name))
        self.cfg.coder_port = 59991
        self.e = Expert(self.cfg)

    def night(self, exam, judge=(True, "ACCEPT. Better.")):
        trained = {"steps": 1, "first_loss": 2.0, "last_loss": 1.0, "seconds": 1, "peak_mib": 1}
        with patch.object(self.e, "collect", return_value={"practice": 1}), patch.object(self.e, "train", return_value=trained), \
                patch.object(self.e, "exam", return_value=exam), patch.object(self.e, "judge", return_value=judge) as asked, \
                patch.object(self.e, "_card_free", nullcontext):
            return self.e.night(log=lambda *a: None), asked

    def test_passing_waits_for_the_owner(self):
        got, _ = self.night(verdict())
        self.assertEqual(got["result"], "passed")
        self.assertEqual(self.e.state()["active"], "")
        self.assertTrue(self.e.use("newest")["ok"])
        self.assertEqual(self.e.state()["active"], "night-001")
        self.assertEqual(self.e.use("base")["before"], "night-001")

    def test_a_failed_check_is_kept_with_its_reason_and_cannot_be_used(self):
        got, asked = self.night(verdict(G4=1))
        self.assertEqual((got["result"], got["why"]), ("held", "exam checks failed: G4"))
        asked.assert_not_called()
        self.assertIn("didn't pass", self.e.use("night-001")["error"])
        self.assertTrue(self.e.use("night-001", force=True)["ok"])

    def test_lessons_build_on_the_best_attempt_without_switching_it_on(self):
        for n, (after, bad) in enumerate(((0.7, "G4"), (0.9, "G3"), (0.5, "G4")), 1):
            exam = verdict(**{bad: 1})
            exam["gates"]["G2"]["tuned"] = after
            self.e.gguf(f"night-{n:03d}").parent.mkdir(parents=True)
            self.e.gguf(f"night-{n:03d}").touch()
            self.night(exam)
        self.assertEqual(self.e.learn_from(self.e.state()), "night-001")
        self.assertEqual(self.night(verdict())[0]["from"], "night-001")
        self.assertEqual(self.e.state()["active"], "")

    def test_the_judge_can_refuse_or_be_missing(self):
        for said in ("REJECT. Odd.", "the judge didn't start"):
            self.assertEqual(self.night(verdict(), (False, said))[0]["result"], "held")

    def test_a_crash_is_recorded(self):
        with patch.object(self.e, "collect", side_effect=ValueError("3 exam questions are in the training data")):
            got = self.e.night(log=lambda *a: None)
        self.assertFalse(got["ok"])
        self.assertIn("exam questions", self.e.state()["adapters"]["night-001"]["why"])

    def test_practice_differs_each_night_and_never_holds_the_exam(self):
        out = self.cfg.home / "d.jsonl"
        with patch.dict("os.environ", {"KGIRL_HOME": str(self.cfg.home)}):
            self.assertEqual(self.e.collect(out, rows=70, seed=0.31), {"practice": 70, "edits": 0, "leaks": 0})
            first = out.read_text()
            self.e.collect(out, rows=70, seed=0.77)
            self.assertNotEqual(first, out.read_text())
            leak = module.build_stage2_suite(module.SUITE_SEED)[0].text
            row = type("R", (), {"jsonl": lambda s: {"prompt": leak, "completion": "x"}})()
            with patch.object(module.practice, "generate", return_value=[row]), self.assertRaises(ValueError):
                self.e.collect(out, rows=1, seed=0.1)

    def test_a_swap_changes_the_running_server_without_a_restart(self):
        for n in ("night-001", "night-002"):
            self.e.gguf(n).parent.mkdir(parents=True)
            self.e.gguf(n).write_text("x")
        self.e._save({"active": "night-001", "adapters": {n: {"result": "passed", "why": "", "made": ""} for n in ("night-001", "night-002")}})
        held = [{"id": i, "path": str(self.e.gguf(n)), "scale": s} for i, (n, s) in enumerate((("night-001", 1.0), ("night-002", 0.0)))]

        def http(port, path, body=None, timeout=0):
            for change in body or []:
                held[change["id"]]["scale"] = change["scale"]
            return held
        with patch.object(module, "_http", http), patch.object(module, "healthy", return_value=True), \
                patch.object(module, "_systemctl") as systemctl:
            self.assertTrue(self.e.use("night-002")["ok"])
            self.assertEqual([h["scale"] for h in held], [0.0, 1.0])
            self.assertTrue(self.e.use("base")["ok"])
            self.assertEqual([h["scale"] for h in held], [0.0, 0.0])
            systemctl.assert_not_called()

    def test_it_stays_off_the_graphics_card_when_serving(self):
        cmd = self.e.command(port=1, names=["a"], gpu=False)
        self.assertEqual(cmd[cmd.index("--device") + 1], "none")
        self.assertIn("--lora-init-without-apply", cmd)
        self.assertEqual(json.dumps(module.Arm(1, 2, 1).lora), '[{"id": 0, "scale": 0.0}, {"id": 1, "scale": 1.0}]')


if __name__ == "__main__":
    unittest.main()
