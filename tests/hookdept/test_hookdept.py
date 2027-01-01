import contextlib
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from kgirl.hookdept import HookError, check, install_snippet, render, save, validate, write_hook
from kgirl.hookdept.__main__ import main

SPEC = {
    "name": "no-force-push", "description": "Refuse force pushes", "event": "PreToolUse",
    "rules": [{"field": "command", "pattern": r"git push\b.*(--force|-f)\b", "action": "block", "message": "No force push."},
              {"field": "content", "pattern": r"\bTODO\b", "only_paths": r"\.py$", "action": "warn", "message": "TODO left."}],
    "examples": [{"field": "command", "text": "git push --force", "expect": "block"},
                 {"field": "command", "text": "git push origin x", "expect": "allow"},
                 {"field": "content", "text": "# TODO", "path": "a.py", "expect": "warn"},
                 {"field": "content", "text": "# TODO", "path": "a.md", "expect": "allow"}]}


def spec(**changes):
    return {**copy.deepcopy(SPEC), **changes}


def run(source, payload):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run([sys.executable, "-I", "-c", source], input=text, capture_output=True, text=True, timeout=10)


class TestSpec(unittest.TestCase):
    def test_good_spec_passes_its_examples(self):
        s = validate(SPEC)
        self.assertEqual(s["name"], "no_force_push")
        self.assertEqual(check(s), [])

    def test_bad_specs_are_refused(self):
        rule = SPEC["rules"][0]
        for bad in ([], {}, spec(name="../evil"), spec(event="Stop"), spec(rules=[]), spec(examples=[]),
                    spec(rules=[{**rule, "pattern": "("}]), spec(rules=[{**rule, "pattern": ".*"}]),
                    spec(rules=[{**rule, "pattern": "(a+)+b"}]), spec(rules=[{**rule, "action": "run"}]),
                    spec(rules=[{**rule, "message": ""}]), spec(rules=[rule] * 13)):
            with self.subTest(bad=bad), self.assertRaises(HookError):
                validate(bad)

    def test_wrong_behaviour_and_one_sided_examples_are_reported(self):
        ex = {"field": "command", "text": "git push", "expect": "block"}
        self.assertIn("expected block, got allow", check(validate(spec(examples=[ex])))[0])
        self.assertTrue(check(validate(spec(examples=[{**ex, "expect": "allow"}]))))


class TestScript(unittest.TestCase):
    def test_spec_text_cannot_become_code(self):
        nasty = '"""\'); import os; os._exit(7) #\\'
        s = validate(spec(description=nasty, rules=[{**SPEC["rules"][0], "message": nasty}]))
        r = run(render(s), {"tool_name": "Bash", "tool_input": {"command": "git push -f"}})
        self.assertEqual(r.returncode, 2)
        self.assertIn(nasty, r.stderr)

    def test_codex_patches_and_multiedit_are_read(self):
        source = render(validate(SPEC))
        patch = "*** Begin Patch\n*** Update File: a.py\n+x = 1  # TODO\n*** End Patch"
        self.assertIn("TODO left", run(source, {"tool_name": "apply_patch", "tool_input": {"command": patch}}).stdout)
        edits = {"file_path": "a.py", "edits": [{"new_string": "# TODO"}]}
        self.assertIn("TODO left", run(source, {"tool_name": "MultiEdit", "tool_input": edits}).stdout)

    def test_errors_and_other_tools_are_allowed(self):
        source = render(validate(SPEC))
        for payload in ("not json", "", {"tool_name": "Read", "tool_input": {"file_path": "TODO"}}, {"tool_input": [1]}):
            self.assertEqual(run(source, payload).returncode, 0)


class TestWriter(unittest.TestCase):
    def test_retries_with_the_problem_then_succeeds(self):
        replies, prompts = ["no idea", json.dumps(spec(event="Nope")), "Sure!\n" + json.dumps(SPEC) + "\nDone"], []

        def ask(system, prompt, temp):
            prompts.append(prompt)
            return replies.pop(0)
        self.assertEqual(write_hook("no force pushes", ask)["name"], "no_force_push")
        self.assertIn("event must be one of", prompts[2])

    def test_user_examples_overrule_the_models(self):
        mine = [{"field": "command", "text": "git push -u origin x", "expect": "block"},
                {"field": "command", "text": "ls", "expect": "allow"}]
        with self.assertRaisesRegex(HookError, "expected block, got allow"):
            write_hook("x", lambda *_: json.dumps(SPEC), mine)

    def test_gives_up_with_a_reason(self):
        with self.assertRaisesRegex(HookError, "after 3 tries"):
            write_hook("x", lambda *_: "gibberish")


class TestSave(unittest.TestCase):
    def test_saves_once_and_stays_out_of_agent_folders(self):
        s = validate(SPEC)
        with tempfile.TemporaryDirectory() as tmp:
            path = save(s, tmp)
            self.assertEqual(run(path.read_text(), {"tool_name": "Bash", "tool_input": {"command": "ls"}}).returncode, 0)
            with self.assertRaises(HookError):
                save(s, tmp)
            for folder in (".claude/hooks", ".codex", ".git/hooks"):
                with self.assertRaises(HookError):
                    save(s, Path(tmp) / folder)
                self.assertFalse((Path(tmp) / folder).exists())
            block = json.loads(install_snippet(s, path))["hooks"]["PreToolUse"][0]
            self.assertTrue(block["matcher"].startswith("Bash|Edit"))

    def test_cli_with_a_spec_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "s.json"
            f.write_text(json.dumps(SPEC))
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.assertEqual(main(["--spec", str(f), "--out", tmp]), 0)
                self.assertEqual(main(["--spec", str(f), "--block", "ls", "--allow", "pwd"]), 1)
            self.assertIn("It is not active", out.getvalue())


if __name__ == "__main__":
    unittest.main()
