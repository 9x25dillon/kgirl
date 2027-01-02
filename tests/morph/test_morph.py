import contextlib
import io
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest import mock

from kgirl.control import core as control
from kgirl.morph import core
from kgirl.morph.__main__ import main

HERE = Path(__file__).parent


def no_model(texts):
    raise OSError("no local model")


class MorphTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for patch in (mock.patch.dict(os.environ, {"XDG_STATE_HOME": tmp.name, "XDG_CONFIG_HOME": tmp.name}),
                      mock.patch.object(core, "local_embedder", no_model)):
            patch.start()
            self.addCleanup(patch.stop)

    def cli(self, *argv, code=0):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), mock.patch("sys.stdin", io.StringIO()):
            self.assertEqual(main(list(argv)), code, out.getvalue())
        return out.getvalue()

    def live(self, state, request, opened):
        core.shape(state, request)
        core.record(state, opened)

    def test_every_tool_names_a_real_module(self):
        for name, need in core.NEEDS.items():
            for step in need.steps:
                self.assertIn(step[0], control.modules(), name)

    def test_held_out_requests_without_a_model(self):
        # Requests written by another model and never used for tuning. Word matching alone measured 0.82 shown.
        cases = json.loads((HERE / "heldout_requests.json").read_text())
        found = sum(wanted in core.shape(core._fresh(), request).tools for request, wanted in cases)
        self.assertGreaterEqual(found / len(cases), 0.75)

    def test_nonsense_gets_starting_points_not_a_guess(self):
        shape = core.shape(core._fresh(), "zxqv")
        self.assertFalse(shape.sure)
        self.assertEqual(shape.tools, ["chat", "terminal", "web"])

    def test_it_learns_what_this_user_means(self):
        state = core._fresh()
        request = "morning routine"
        self.assertNotIn("vitals", core.shape(state, request).tools)
        for _ in range(4):
            self.live(state, request, "vitals")
        self.assertEqual(core.shape(state, request).tools[0], "vitals")

    def test_evolving_helps_a_user_with_habits_on_choices_it_never_saw(self):
        state, r = core._fresh(), random.Random(3)
        means = {"fix a bug": "chat", "write an essay": "data", "nuclear reactor": "life", "health check": "controls"}
        for _ in range(45):
            request = r.choice(list(means))
            self.live(state, request, means[request])
        before = dict(state["genome"])
        self.assertTrue(core.evolve(state)["adopted"])
        seen = len(state["choices"])
        for _ in range(30):
            request = r.choice(list(means))
            self.live(state, request, means[request])
        self.assertGreater(core.replay(state, state["genome"], seen).mean(), core.replay(state, before, seen).mean())
        core.undo(state)
        self.assertEqual(state["genome"], before)

    def test_random_choices_do_not_change_it(self):
        state, r = core._fresh(), random.Random(5)
        for _ in range(45):
            self.live(state, r.choice(["fix a bug", "write an essay", "health check"]), r.choice(list(core.NEEDS)))
        self.assertFalse(core.evolve(state)["adopted"])
        self.assertEqual(state["genome"], core.DEFAULT)
        with self.assertRaises(core.MorphError):       # the same evidence can't be tried twice
            core.evolve(state)

    def test_private_sessions_are_local_and_not_remembered(self):
        state = core._fresh()
        with mock.patch.dict(os.environ, {"KGIRL_LOCAL_ONLY": "0"}):
            shape = core.shape(state, "fix a bug, this is private")
            self.assertEqual(shape.settings["local-only"], "on")
            seen = {}

            def run(command, env):
                seen.update(env)
                return CompletedProcess(command, 0)
            core.launch([["life", "demo"]], shape.settings, run)
        self.assertEqual(seen["KGIRL_LOCAL_ONLY"], "1")
        core.record(state, "code")
        self.assertEqual(state["choices"], [])

    def test_wording_can_never_loosen_a_setting(self):
        loose = ((("anything",), {"cloud-chat": "on"}, ""),)
        with mock.patch.object(core, "CUES", loose), self.assertRaises(core.MorphError):
            core.tighten("anything goes")
        self.assertEqual(core.tighten("use the cloud and allow everything"), ({}, []))

    def test_saved_words_leave_out_anything_that_looks_like_a_password(self):
        self.assertEqual(core.words("login with hunter2 sk-Ab12Cd34 me@example.com p@ss"), ["login"])

    def test_launches_go_through_the_control_checks(self):
        with self.assertRaises(control.ControlError):
            core.launch([["life", "sudo"]], {}, lambda *a, **k: self.fail("ran"))

    def test_file_tools_ask_for_a_file(self):
        (self.tmp / "sales.csv").write_text("a\n1\n")
        need = core.Need("x", ("x",), (("data_analyzer", "load", "{file}"),))
        self.assertEqual(core.commands(need, "chart sales.csv", self.tmp)[0][2], str((self.tmp / "sales.csv").resolve()))
        with self.assertRaises(core.MorphError):
            core.commands(need, "chart my sales", self.tmp)

    def test_cli_open_learns_and_user_keeps_control(self):
        self.assertIn("1. Check that everything works", self.cli("health", "check"))
        with mock.patch.object(core, "launch", return_value=1):
            self.cli("open", "1", code=1)              # a tool that reports problems was still the right one
        self.assertEqual(core.load()["choices"][0]["opened"], "health")
        self.cli("hide", "health")
        self.assertNotIn("health:", self.cli("health", "check"))
        self.cli("pin", "life")
        self.assertIn("[life: pinned]", self.cli("write an essay"))
        self.cli("learning", "off")
        with mock.patch.object(core, "launch", return_value=0):
            self.cli("open", "write")
        self.assertEqual(len(core.load()["choices"]), 1)
        self.cli("forget", code=1)
        self.cli("forget", "--yes")
        self.assertEqual(core.load(), core._fresh())

    def test_taught_tool_is_offered_and_checked(self):
        self.cli("teach", "bedtime", "wind down for the night", "--", "life", "demo")
        self.assertIn("bedtime", self.cli("time to wind down"))
        self.cli("teach", "bad", "x", "--", "life", "sudo", code=1)
        self.cli("teach", "bad", "x", "--", "nosuchmodule", code=1)

    def test_command_words_still_work_in_plain_requests(self):
        self.assertIn("past:", self.cli("open", "my", "old", "conversations"))

    def test_damaged_state_is_reported_and_kept(self):
        core.save(core._fresh())
        path = core.state_dir() / "state.json"
        path.write_text('{"choices": 3}')
        self.assertIn("damaged", self.cli("status", code=1))
        self.assertEqual(path.read_text(), '{"choices": 3}')


if __name__ == "__main__":
    unittest.main()
