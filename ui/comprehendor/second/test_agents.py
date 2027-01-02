"""Spoken orders open a coding agent and hand it the work. Nothing launches for real."""

import tempfile
import unittest
from pathlib import Path

from agents import give, take
from myself import Myself
from ways import Ways

PARTS = 'window.KGIRL={"things":{}}'


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.opened = []

    def launch(self, argv, cwd, title, hold):
        self.opened.append((argv, cwd, title, hold))

    def test_open_and_dictate_do_not_skip_the_agents_own_prompts(self):
        home = str(Path.home())
        one = take("open claude code", launcher=self.launch)
        self.assertIn("Opened Claude Code", one["reply"])
        self.assertEqual(self.opened[0][0], ["claude"])
        self.assertEqual(self.opened[0][1], home)
        self.assertFalse(self.opened[0][3])

        told = take("tell codex to fix the parser", launcher=self.launch)
        self.assertIn("fix the parser", told["reply"])
        self.assertEqual(self.opened[1][0], ["codex", "fix the parser"])
        self.assertNotIn("--dangerously-skip-permissions", self.opened[1][0])
        self.assertNotIn("--always-approve", self.opened[1][0])
        self.assertNotIn("--full-exec", self.opened[1][0])
        self.assertNotIn("--yes", self.opened[1][0])

        agy = take("ask antigravity to add a test", launcher=self.launch)
        self.assertEqual(
            self.opened[2][0], ["agy", "--prompt-interactive", "add a test"]
        )
        self.assertIn("Antigravity", agy["reply"])

        girl = take("have kgirl index the notes", launcher=self.launch)
        self.assertEqual(girl and self.opened[3][0][:3], ["kgirl", "chat", "--dir"])
        self.assertEqual(self.opened[3][0][-1], "index the notes")
        self.assertTrue(self.opened[3][3])
        self.assertNotIn("--yes", self.opened[3][0])
        self.assertNotIn("--full-exec", self.opened[3][0])

    def test_a_folder_and_the_whole_crew(self):
        work = Path(tempfile.mkdtemp(prefix="agent-voice-"))
        self.addCleanup(lambda: work.rmdir())
        told = take(
            f"tell grok to fix the tests in {work}", launcher=self.launch
        )
        self.assertIn(str(work), told["reply"])
        self.assertEqual(self.opened[0][0], ["grok", "fix the tests"])
        self.assertEqual(self.opened[0][1], str(work.resolve()))

        crew = take("open my coding agents", launcher=self.launch)
        names = [call[0][0] for call in self.opened[1:]]
        self.assertEqual(names, ["claude", "codex", "agy", "grok"])
        self.assertIn("Claude Code", crew["reply"])
        self.assertIn("Grok", crew["reply"])

    def test_the_next_sentence_is_the_work_and_chat_is_not(self):
        armed = take("dictate to codex", launcher=self.launch)
        self.assertEqual(armed["pending"], "codex")
        self.assertEqual(self.opened, [])
        self.assertIsNone(take("how are you", launcher=self.launch))
        self.assertIsNone(take("open firefox", launcher=self.launch))
        secret = take("tell claude to look around in ~/.ssh", launcher=self.launch)
        self.assertEqual(secret["reply"], "That file stays closed.")
        self.assertEqual(self.opened, [])
        posted = give("claude", "tweet hello", launcher=self.launch)
        self.assertIn("won't post", posted)
        self.assertEqual(self.opened, [])

    def test_the_face_waits_one_sentence_then_opens(self):
        root = Path(tempfile.mkdtemp(prefix="agent-face-"))
        self.addCleanup(lambda: root.joinpath("k.js").unlink(missing_ok=True) or root.rmdir())
        marker = root / "k.js"
        marker.write_text(PARTS)
        ways = Ways(str(root), marker)
        ways.me = Myself(str(root))
        ways.launcher = self.launch
        self.assertIn("Codex", ways.direct("dictate to codex", "talk"))
        reply = ways.direct("fix the parser", "talk")
        self.assertIn("fix the parser", reply)
        self.assertEqual(self.opened[0][0], ["codex", "fix the parser"])
        self.assertIsNone(ways.direct("hello there", "talk"))
        self.assertEqual(len(self.opened), 1)


if __name__ == "__main__":
    unittest.main()
