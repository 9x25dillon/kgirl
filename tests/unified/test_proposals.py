"""Drafts never touch a file; only a person at a terminal can apply one."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kgirl.unified import proposals as p


class ProposalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        env = patch.dict(os.environ, {"XDG_STATE_HOME": str(self.dir / "state")})
        env.start()
        self.addCleanup(env.stop)
        self.f = self.dir / "CLAUDE.md"
        self.f.write_text("# Rules\nkeep this\n")

    def yes(self, _):
        return "APPROVED"

    def test_a_draft_changes_nothing_until_approved_and_can_be_undone(self):
        n = p.propose(self.f, "# Rules\nkeep this\nnew\n", "why", "x")
        self.assertEqual(self.f.read_text(), "# Rules\nkeep this\n")
        self.assertIn("+new", p.diff(n))
        self.assertEqual(p.apply(n, lambda q: "yes"), "Nothing was changed.")
        self.assertNotIn("new", self.f.read_text())
        p.apply(n, self.yes)
        self.assertIn("new", self.f.read_text())
        p.undo(n, lambda q: "UNDO")
        self.assertEqual(self.f.read_text(), "# Rules\nkeep this\n")
        events = [json.loads(x)["event"] for x in (self.dir / "state/kgirl/proposals/log.jsonl").read_text().splitlines()]
        self.assertEqual(events, ["drafted", "left", "applied", "undone"])

    def test_agents_and_scripts_cannot_apply(self):
        n = p.propose(self.f, "x\n", "why", "x")
        with patch.dict(os.environ, {"CLAUDECODE": "1"}), self.assertRaisesRegex(p.No, "only you"):
            p.apply(n)
        with patch.dict(os.environ, {v: "" for v in p.AGENTS}), patch("sys.stdin.isatty", return_value=False), \
                self.assertRaisesRegex(p.No, "at a terminal"):
            p.apply(n)
        self.assertIn("keep this", self.f.read_text())

    def test_a_file_that_moved_on_is_left_alone(self):
        n = p.propose(self.f, "x\n", "why", "x")
        self.f.write_text("someone else's work\n")
        with self.assertRaisesRegex(p.No, "changed since"):
            p.apply(n, self.yes)
        self.assertEqual(self.f.read_text(), "someone else's work\n")

    def test_a_draft_that_breaks_the_file_is_refused(self):
        j = self.dir / "settings.json"
        j.write_text("{}")
        for path, text in ((j, "{"), (self.dir / "hook.py", "def (:")):
            with self.assertRaisesRegex(p.No, "would break"):
                p.propose(path, text, "why", "x")
        with self.assertRaises(p.No):
            p.propose(self.dir / ".env", "A=1", "why", "x")

    def test_refresh_touches_only_its_own_section(self):
        with patch.object(p, "now", side_effect=[f"{p.START}\none\n{p.END}", f"{p.START}\ntwo\n{p.END}", f"{p.START}\ntwo\n{p.END}"]):
            p.refresh([str(self.f)])
            p.apply(1, self.yes)
            p.refresh([str(self.f)])
            p.apply(2, self.yes)
            self.assertTrue(self.f.read_text().startswith("# Rules\nkeep this\n"))
            self.assertEqual((self.f.read_text().count("two"), self.f.read_text().count("one")), (1, 0))
            self.assertIn("already up to date", p.refresh([str(self.f)])[0])

    def test_the_model_must_name_text_that_is_there(self):
        good = '{"why": "asked", "edits": [{"old": "keep this", "new": "keep this\\nand that"}]}'
        n = p.draft(str(self.f), "add and that", lambda m: f"```json\n{good}\n```")
        self.assertIn("+and that", p.diff(n))
        for bad in ('{"why": "x", "edits": [{"old": "absent", "new": "y"}]}', "sorry"):
            with self.assertRaises(p.No):
                p.draft(str(self.f), "x", lambda m: bad)


if __name__ == "__main__":
    unittest.main()
