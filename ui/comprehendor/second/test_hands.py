"""Explicit file and computer requests are carried out. Chat is not."""

import tempfile
import unittest
from pathlib import Path

import hands
from myself import Myself
from ways import Ways

PARTS = 'window.KGIRL={"things":{}}'


class HandTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.root = Path(self.td.name)
        self.undo = self.root / "undo"
        self.undo.mkdir()

    def act(self, text, **kw):
        kw.setdefault("undo_dir", self.undo)
        return hands.act(text, **kw)

    def test_write_read_edit_append_delete_round_trip(self):
        path = self.root / "note.txt"
        wrote = self.act(f"write {path} saying hello")
        self.assertIn("Wrote", wrote)
        self.assertEqual(path.read_text(), "hello\n")
        self.assertEqual(self.act(f"read {path}"), "hello")
        changed = self.act(f"edit {path} replace hello with goodbye")
        self.assertIn("Changed 1", changed)
        self.assertEqual(path.read_text(), "goodbye\n")
        self.act(f"append friend to {path}")
        self.assertEqual(path.read_text(), "goodbye\nfriend\n")
        self.act(f"delete the file {path}")
        self.assertFalse(path.exists())
        backups = list(self.undo.iterdir())
        self.assertTrue(backups)
        self.assertTrue(any(b.read_text() == "hello\n" for b in backups))

    def test_move_copy_and_folder(self):
        src = self.root / "a.txt"
        src.write_text("one\n")
        dst = self.root / "b.txt"
        copy = self.root / "c.txt"
        folder = self.root / "box"
        self.assertIn("Moved", self.act(f"move {src} to {dst}"))
        self.assertFalse(src.exists())
        self.assertEqual(dst.read_text(), "one\n")
        self.assertIn("Copied", self.act(f"copy {dst} to {copy}"))
        self.assertEqual(copy.read_text(), "one\n")
        self.assertIn("Made", self.act(f"make folder {folder}"))
        self.assertTrue(folder.is_dir())

    def test_spoken_path_and_list(self):
        folder = self.root / "notes"
        folder.mkdir()
        (folder / "a.txt").write_text("seen\n")
        heard = self.act(
            "read " + str(folder / "a.txt").replace("/", " slash ").replace(".", " dot ")
        )
        self.assertEqual(heard, "seen")
        direct = self.act(f"read {folder / 'a.txt'}")
        self.assertEqual(direct, "seen")
        listed = self.act(f"list the folder {folder}")
        self.assertEqual(listed, "a.txt")

    def test_tilde_slash_dot_speech(self):
        path = Path.home() / ".local/share/second/hands-speech-test.txt"
        if path.exists():
            self.skipTest("speech test file already exists")
        # Keep the file under home, which is an allowed root, then remove it.
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        said = self.act(
            "write tilde slash .local slash share slash second slash hands-speech-test.txt saying spoken",
            undo_dir=self.undo,
        )
        self.assertIn("Wrote", said)
        self.assertEqual(path.read_text(), "spoken\n")
        self.assertEqual(
            self.act("read tilde slash .local slash share slash second slash hands-speech-test.txt"),
            "spoken",
        )

    def test_secrets_sudo_wipe_and_posting_stay_refused(self):
        env = self.root / ".env"
        self.assertEqual(self.act(f"write {env} saying no"), "That file stays closed.")
        self.assertFalse(env.exists())
        self.assertEqual(self.act("read ~/.ssh/id_rsa"), "That file stays closed.")
        calls = []
        self.assertEqual(
            self.act("run sudo ls", runner=lambda a, c: calls.append(a) or (0, "")),
            "I won't run that.",
        )
        self.assertEqual(calls, [])
        self.assertEqual(
            self.act("run rm -rf /tmp/nope", runner=lambda a, c: calls.append(a) or (0, "")),
            "Say the one file to delete, with no flags.",
        )
        self.assertEqual(
            self.act("run bash -c 'echo hi'", runner=lambda a, c: calls.append(a) or (0, "")),
            "I won't run that.",
        )
        self.assertEqual(
            self.act("tweet hello world"),
            "I won't post or message anyone from here.",
        )
        before = Path("/etc/hostname").read_text()
        self.assertEqual(
            self.act("write /etc/hostname saying taken"), "That file stays closed."
        )
        self.assertEqual(Path("/etc/hostname").read_text(), before)

    def test_an_explicit_command_runs_and_chat_does_not(self):
        seen = {}

        def runner(argv, cwd):
            seen["argv"] = argv
            seen["cwd"] = cwd
            return 0, "clean"

        out = self.act("run git status", runner=runner)
        self.assertEqual(seen["argv"], ["git", "status"])
        self.assertIn("clean", out)
        forced = {}

        def force(argv, cwd):
            forced["argv"] = argv
            return 0, "pushed"

        self.assertIn("pushed", self.act("run git push --force", runner=force))
        self.assertEqual(forced["argv"], ["git", "push", "--force"])
        opened = []
        self.assertEqual(
            self.act("open firefox", opener=lambda k, t: opened.append((k, t))),
            "Opened firefox.",
        )
        self.assertEqual(opened, [("app", "firefox")])
        for chat in (
            "write a python script",
            "how are you",
            "remove the leftovers",
            "how do i fix a tire",
            "start listening",
            "run florbnicate the soup",
        ):
            self.assertIsNone(self.act(chat), chat)

    def test_the_face_reads_when_asked(self):
        marker = self.root / "k.js"
        marker.write_text(PARTS)
        note = self.root / "page.txt"
        note.write_text("from the face\n")
        ways = Ways(str(self.root), marker)
        ways.me = Myself(str(self.root))
        self.assertEqual(ways.direct(f"read {note}", "talk"), "from the face")
        self.assertIsNone(ways.direct("write a note to mum", "write"))


if __name__ == "__main__":
    unittest.main()
