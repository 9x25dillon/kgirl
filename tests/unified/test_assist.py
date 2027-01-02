"""The voice companion's agent: honest about what it did, and asking before it changes anything."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from kgirl.harness.mind.desktop import DesktopController, WorkspaceError
from kgirl.unified import assist, everything, models


def call(name, **args):
    return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def says(text):
    return {"content": text}


class AgentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path.home() / ".cache")
        self.addCleanup(tmp.cleanup)
        self.dir, self.asked, self.yes = Path(tmp.name), [], True
        self.hands = assist.Hands(DesktopController(confirm=self.confirm, full_exec=False, cwd=self.dir))

    def confirm(self, question, detail):
        self.asked.append(question)
        return self.yes

    def agent(self, *replies):
        self.sent, left = [], iter(replies)

        def think(messages):
            self.sent.append(messages)
            return next(left)
        return assist.Agent(self.hands, think)

    def test_a_claim_without_an_action_is_sent_back(self):
        f = self.dir / "a.txt"
        f.write_text("x")
        a = self.agent(says("I've renamed it to b.txt."), call("move_file", source=str(f), destination="b.txt"), says("It's b.txt now."))
        self.assertEqual(a.do("rename a.txt to b.txt"), "It's b.txt now.")
        self.assertTrue((self.dir / "b.txt").exists())
        self.assertIn("hasn't happened", self.sent[1][-1]["content"])

    def test_a_repeated_false_claim_never_reaches_the_person(self):
        a = self.agent(says("The file has been deleted."), says("The file has been deleted."))
        self.assertEqual(a.do("delete a.txt"), "I didn't manage to do that. Nothing was changed.")

    def test_promising_is_not_doing(self):
        a = self.agent(says("Switching the lights to blue."), says("Switching the lights to blue."))
        self.assertEqual(a.do("please switch the lights to blue"), "I didn't manage to do that. Nothing was changed.")

    def test_switching_models_needs_no_model(self):
        out = io.StringIO()
        with patch.object(models, "use", return_value="x answers from the next question") as use:
            assist.main(io.StringIO('{"do": "Use the large model."}\n'), out)
        use.assert_called_once_with("large")
        self.assertIn("All right, x answers", out.getvalue())

    def test_a_plain_answer_is_left_alone(self):
        self.assertEqual(self.agent(says("It was last changed in May.")).do("when is the exam?"), "It was last changed in May.")

    def test_a_no_keeps_the_file(self):
        f = self.dir / "a.txt"
        f.write_text("x")
        self.yes = False
        self.agent(call("trash", path=str(f)), says("You said no, so I left it.")).do("delete a.txt")
        self.assertTrue(f.exists())
        self.assertTrue(self.asked)

    def test_adding_a_line_keeps_the_rest(self):
        f = self.dir / "a.txt"
        f.write_text("one")
        self.hands.add_line(str(f), "two")
        self.assertEqual(f.read_text(), "one\ntwo\n")

    def test_a_move_never_lands_on_another_file(self):
        for n in "ab":
            (self.dir / n).write_text(n)
        with self.assertRaises(WorkspaceError):
            self.hands.move_file(str(self.dir / "a"), str(self.dir / "b"))
        self.assertEqual((self.dir / "b").read_text(), "b")

    def test_a_missing_file_names_what_is_there(self):
        (self.dir / "rent-march.pdf").write_text("x")
        with self.assertRaisesRegex(WorkspaceError, "rent-march.pdf"):
            self.hands.move_file(str(self.dir / "rent.pdf"), "x.pdf")

    def test_a_call_written_as_text_is_still_a_call(self):
        got = assist._calls(says('```json\n{"name": "media", "arguments": {"action": "pause"}}\n```'))
        self.assertEqual(got, [("media", {"action": "pause"}, "")])
        self.assertEqual(assist._calls(says('{"name": "Sam", "arguments": {}}')), [])

    def test_only_commands_that_look_go_unasked(self):
        for c in ("docker ps", "docker images -q | wc -l", "ps aux | grep reaper", "git status"):
            self.assertTrue(assist.only_looks(c), c)
        for c in ("docker rm x", "docker ps; rm a", "docker ps | tee x", "ps | grep x ~/.ssh/id", "git log --output=x", "df > x",
                  "ps $(rm a)", "git -c a=b log", "ps | sort -o x", "ls"):
            self.assertFalse(assist.only_looks(c), c)
        self.hands.run_command("uname")
        self.assertEqual(self.asked, [])
        self.hands.run_command("true")
        self.assertEqual(len(self.asked), 1)

    def test_lines_in_and_out(self):
        out = io.StringIO()
        with patch.object(assist.Hands, "open_app", return_value="launched Reaper (pid=3)"):
            assist.main(io.StringIO('{"open": "reaper"}\n'), out)
        self.assertEqual(json.loads(out.getvalue()), {"say": "Opened Reaper."})


class ModelTests(unittest.TestCase):
    def test_a_call_keeps_its_meaning_between_servers(self):
        made = {"tool_calls": [{"id": "1", "function": {"name": "media", "arguments": '{"action": "pause"}'}}]}
        self.assertEqual(assist._shaped(made, True)["tool_calls"][0]["function"]["arguments"], {"action": "pause"})
        self.assertEqual(assist._shaped(assist._shaped(made, True), False)["tool_calls"][0]["function"]["arguments"], '{"action": "pause"}')

    def test_your_choice_comes_first_then_accuracy(self):
        for picked, on, want in (("llama3.2:3b", True, "llama3.2:3b"), ("", True, "qwen4"), ("", False, models.QUICK)):
            with patch.object(models, "read", return_value={"voice_model": picked}), patch.object(models, "large_on", return_value=on):
                self.assertEqual(models.brain()[1], want)

    def test_a_model_without_tools_is_not_switched_to(self):
        known = [{"name": "deep-9b", "gb": 1, "tools": False}, {"name": "a-7b", "gb": 1, "tools": True}]
        with patch.object(models, "local", return_value=known), patch.object(models, "remember") as kept, \
                patch.object(models.subprocess, "run"):
            self.assertIn("can't use tools", models.use("deep 9b"))
            self.assertIn("which one", models.use("zebra"))
            kept.assert_not_called()
            self.assertIn("a-7b answers", models.use("A 7B"))
            kept.assert_called_once_with(voice_model="a-7b")

    def test_the_last_run_is_told_in_words(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "x/runs/20270101T103011Z"
            run.mkdir(parents=True)
            self.assertEqual(models.last_training(Path(tmp)), "no runs yet")
            log = run / "ablated_dual_autopilot.log"
            log.write_text('noise\n{\n "status": "rolled_back", "baseline_nll": 7.73, "final_inference_nll": 6.92, '
                           '"judge_text": "UNAVAILABLE", "temper_gates": {"G0": true, "G2": false}\n}\n')
            said = models.last_training(Path(tmp))
            self.assertIn("rolled back. Its error went from 7.73 to 6.92", said)
            self.assertIn("checks G2 failed, and the judge model wasn't running", said)
            log.write_text("Traceback")
            self.assertIn("stopped before", models.last_training(Path(tmp)))

    def test_the_expert_is_switched_by_spoken_names(self):
        for said, want in (("night 1", "night-001"), ("the newest one", "newest"), ("the original", "base"), ("base", "base")):
            fake = SimpleNamespace(use=lambda name: {"ok": True, "active": name, "before": "base"})
            with patch.object(everything, "expert", return_value=fake):
                self.assertIn(f"answers with {want}.", models.use_expert(said))
        for words, name in (("use adapter night 12", "night 12"), ("Switch to the newest adapter", "newest"), ("load the base adapter", "base")):
            m = assist._ADAPTER.fullmatch(words)
            self.assertEqual(m[1] or m[2], name)
            self.assertIsNone(assist._SWITCH.fullmatch(words))


class EverythingTests(unittest.TestCase):
    def test_the_nightly_lesson_is_scheduled_once_and_waits_its_turn(self):
        seen = []

        def run(argv, **kw):
            seen.append(argv)
            return SimpleNamespace(returncode=0, stdout="active" if len(seen) > 2 else "", stderr="")
        here = Path(__file__)
        fake = SimpleNamespace(q8=here, cfg=SimpleNamespace(llama_server=here), serve=lambda: {"ok": True, "active": "base"})
        with patch.object(everything, "expert", return_value=fake), patch.object(everything, "_env", return_value={}):
            self.assertEqual(everything.start_expert(run), "ready, answering with base")
            self.assertEqual(len(seen), 2)
            self.assertIn("kgirl-dual-nightly.service", " ".join(seen[1]))
            everything.start_expert(run)
        self.assertEqual(len(seen), 3)

    def test_one_broken_part_does_not_stop_the_rest(self):
        good = {f"start_{n}": (lambda *a: "ready") for n in ("models", "large", "expert", "council", "daemon", "studio", "companion")}

        def bad():
            raise OSError("no voice")
        with patch.multiple(everything, start_voice=bad, **good):
            report = everything.up()
        self.assertEqual(report["voice"], "couldn't start: no voice")
        self.assertEqual(report["companion"], "ready")

    def test_a_service_gets_its_name_folder_and_settings(self):
        seen = []

        def run(argv, **kw):
            seen.append(argv)
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        self.assertIsNone(everything.serve("voice", ["python", "-m", "x"], cwd=Path("/v"), env={"A": "1"}, run=run))
        self.assertIn("--unit=kgirl-voicebox", seen[-1])
        self.assertIn("--setenv=A=1", seen[-1])
        self.assertEqual(seen[-1][-4:], ["--", "python", "-m", "x"])


if __name__ == "__main__":
    unittest.main()
