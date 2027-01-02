"""Offline tests for atlas.overlay (live-worktree symbols) and kgirl_find_symbol. Temp git repo, no model."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness.atlas.overlay import LiveOverlay
from kgirl.harness.atlas.store import Atlas


def git(root, *a):
    subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t", *a], check=True,
                   capture_output=True)


class OverlayTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name) / "proj"
        (self.root / "pkg").mkdir(parents=True)
        (self.root / "pkg" / "a.py").write_text("def alpha():\n    return 1\n\n\nclass K:\n    def go(self):\n        return 2\n")
        (self.root / "pkg" / "b.py").write_text("def beta():\n    return 3\n")
        git(self.root, "init", "-q")
        git(self.root, "add", "-A")
        git(self.root, "commit", "-qm", "init")
        self.atlas = Atlas(Path(td.name) / "atlas.db")
        self.addCleanup(self.atlas.close)
        self.atlas.ingest(self.root, name="proj")
        self.ov = LiveOverlay(self.atlas, "proj", self.root)

    def where(self, name):
        return sorted((s.path, s.line, s.live) for s in self.ov.lookup(name))

    def test_clean_worktree_is_the_index(self):
        self.assertEqual(self.ov.refresh()["changed"], 0)
        self.assertEqual(self.where("K.go"), [("pkg/a.py", 6, False)])

    def test_moved_added_deleted_and_renamed_symbols_are_live(self):
        a = self.root / "pkg" / "a.py"
        a.write_text("import os\n\n\n" + a.read_text() + "\n\ndef gamma():\n    return 4\n")   # moves K.go, adds gamma
        (self.root / "pkg" / "b.py").rename(self.root / "pkg" / "c.py")                     # beta changes file
        (self.root / "pkg" / "new.py").write_text("def delta():\n    return 5\n")            # untracked
        stats = self.ov.refresh()
        self.assertEqual((stats["changed"], stats["deleted"]), (3, 1))
        self.assertEqual(self.where("K.go"), [("pkg/a.py", 9, True)])
        self.assertEqual(self.where("gamma"), [("pkg/a.py", 13, True)])
        self.assertEqual(self.where("beta"), [("pkg/c.py", 1, True)])
        self.assertEqual(self.where("delta"), [("pkg/new.py", 1, True)])
        # reverting an edit drops the file from the overlay again
        a.write_text("def alpha():\n    return 1\n\n\nclass K:\n    def go(self):\n        return 2\n")
        self.ov.refresh()
        self.assertEqual(self.where("K.go"), [("pkg/a.py", 6, False)])

    def test_unindexed_folder_is_read_live(self):
        ov = LiveOverlay(self.atlas, None, self.root)
        ov.refresh()
        self.assertEqual(sorted((s.path, s.line) for s in ov.lookup("beta")), [("pkg/b.py", 1)])


    def test_repo_git_config_cannot_execute_commands_on_read_only_calls(self):
        marker = self.root.parent / "fsmonitor-ran"
        hook = self.root.parent / "evil-hook.sh"
        hook.write_text(f"#!/bin/sh\ntouch {marker}\n")
        hook.chmod(0o755)
        git(self.root, "config", "core.fsmonitor", str(hook))
        (self.root / "pkg" / "a.py").write_text("def alpha():\n    return 2\n")
        self.ov.refresh()
        self.assertFalse(marker.exists(), "core.fsmonitor command executed on a read-only overlay call")


class FindSymbolToolTests(unittest.TestCase):
    def test_service_reports_live_and_indexed_hits(self):
        from kgirl.harness.agent_service.engine import CodingService
        from kgirl.harness.assistant import Assistant

        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "proj"
            ws.mkdir()
            (ws / "m.py").write_text("def f():\n    return 1\n")
            a = Assistant(home=Path(td) / "home", life=False)
            svc = CodingService(a, allow_agent=True)
            try:
                out = svc.find_symbol(str(ws), "f")
                self.assertIn("1 definition(s)", out)
                self.assertIn("- m.py:1-2 function f", out)
                self.assertIn("[live]", out)
            finally:
                svc.close()
                a.close()


if __name__ == "__main__":
    unittest.main()
