"""Regression tests for transactional multi-file application in WorkspaceRegistry.apply_files."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests.harness._fixtures  # noqa: F401  (puts src on sys.path)
from kgirl.harness.agent_service import workspaces
from kgirl.harness.agent_service.policy import CommandPolicy


class ApplyTransactionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ws = Path(self.tmp.name) / "proj"
        self.ws.mkdir()
        (self.ws / "a.py").write_text("A0\n", encoding="utf-8")
        (self.ws / "b.py").write_text("B0\n", encoding="utf-8")
        self.journal = workspaces.JournalStore(Path(self.tmp.name) / "journal.db")
        self.addCleanup(self.journal.close)
        self.reg = workspaces.WorkspaceRegistry(self.journal, CommandPolicy())
        self.env = mock.patch.dict(os.environ, {"KGIRL_IGNORE_PORTER": "1"}, clear=False)
        self.env.start()
        self.addCleanup(self.env.stop)

    def _apply(self, files):
        return self.reg.apply_files(str(self.ws), files, caller="forge-test", tool="apply")

    def _active(self):
        return self.journal.active_changes(str(self.ws.resolve()))

    def test_successful_multi_file_apply_journals_every_file(self):
        res = self._apply({"a.py": ("A0\n", "A1\n"), "b.py": ("B0\n", "B1\n")})
        self.assertEqual(res["conflicts"], [])
        self.assertEqual(sorted(res["applied"]), ["a.py", "b.py"])
        self.assertEqual(len(res["change_ids"]), 2)
        self.assertEqual((self.ws / "a.py").read_text(), "A1\n")
        self.assertEqual((self.ws / "b.py").read_text(), "B1\n")
        self.assertEqual(len(self._active()), 2)

    def test_write_failure_rolls_back_already_applied_files(self):
        real_replace = os.replace

        def fail_on_b(src, dst):
            if Path(dst).name == "b.py":
                raise OSError("simulated disk full")
            return real_replace(src, dst)

        with mock.patch.object(workspaces.os, "replace", side_effect=fail_on_b):
            with self.assertRaises(OSError):
                self._apply({"a.py": ("A0\n", "A1\n"), "b.py": ("B0\n", "B1\n")})
        self.assertEqual((self.ws / "a.py").read_text(), "A0\n")
        self.assertEqual((self.ws / "b.py").read_text(), "B0\n")
        self.assertEqual(self._active(), [])
        audit = self.journal.recent_audit(str(self.ws.resolve()), limit=10)
        self.assertTrue(any("rolled back" in a["outcome"] for a in audit))

    def test_created_file_is_removed_on_rollback(self):
        real_replace = os.replace

        destinations = []

        def fail_on_b(src, dst):
            name = Path(dst).name
            destinations.append(name)
            if name == "b.py":
                raise OSError("simulated disk full")
            result = real_replace(src, dst)
            if name == "a_new.py":
                self.assertEqual(Path(dst).read_text(), "NEW\n")
            return result

        with mock.patch.object(workspaces.os, "replace", side_effect=fail_on_b):
            with self.assertRaises(OSError):
                self._apply({"a_new.py": (None, "NEW\n"), "b.py": ("B0\n", "B1\n")})
        self.assertEqual(destinations, ["a_new.py", "b.py"])
        self.assertFalse((self.ws / "a_new.py").exists())
        self.assertEqual((self.ws / "b.py").read_text(), "B0\n")
        self.assertEqual(self._active(), [])

    def test_journal_failure_after_write_still_rolls_back(self):
        real_record = self.journal.record_change

        def fail_on_b(*args, **kwargs):
            if args[1] == "b.py":
                raise RuntimeError("simulated journal failure")
            return real_record(*args, **kwargs)

        with mock.patch.object(self.journal, "record_change", side_effect=fail_on_b):
            with self.assertRaises(RuntimeError):
                self._apply({"a.py": ("A0\n", "A1\n"), "b.py": ("B0\n", "B1\n")})
        self.assertEqual((self.ws / "a.py").read_text(), "A0\n")
        self.assertEqual((self.ws / "b.py").read_text(), "B0\n")
        self.assertEqual(self._active(), [])

    def test_atomic_write_leaves_original_intact_when_replace_fails(self):
        target = self.ws / "a.py"
        with mock.patch.object(workspaces.os, "replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                workspaces._atomic_write_bytes(target, b"A1\n")
        self.assertEqual(target.read_text(), "A0\n")
        leftovers = [p.name for p in self.ws.iterdir() if "kgirl-tmp" in p.name]
        self.assertEqual(leftovers, [])

    def test_preimage_conflict_writes_nothing(self):
        res = self._apply({"a.py": ("WRONG\n", "A1\n"), "b.py": ("B0\n", "B1\n")})
        self.assertEqual(res["applied"], [])
        self.assertIn("a.py", res["conflicts"])
        self.assertEqual((self.ws / "a.py").read_text(), "A0\n")
        self.assertEqual((self.ws / "b.py").read_text(), "B0\n")
        self.assertEqual(self._active(), [])

    def test_atomic_write_fsyncs_temp_and_parent(self):
        target = self.ws / "a.py"
        fsync_fds = []
        open_calls = []
        parent_fd = 9001

        def record_open(path, flags):
            open_calls.append((Path(path), flags))
            return parent_fd

        with (
            mock.patch.object(workspaces.os, "fsync", side_effect=fsync_fds.append),
            mock.patch.object(workspaces.os, "open", side_effect=record_open),
            mock.patch.object(workspaces.os, "close") as close,
        ):
            workspaces._atomic_write_bytes(target, b"A1\n")

        self.assertEqual(len(fsync_fds), 2)
        self.assertNotEqual(fsync_fds[0], parent_fd)
        self.assertEqual(fsync_fds[1], parent_fd)
        self.assertEqual(open_calls, [(target.parent, os.O_RDONLY | os.O_DIRECTORY)])
        close.assert_called_once_with(parent_fd)

    def test_journal_mark_undone_failure_leaves_row_active_and_file_restored(self):
        real_replace = os.replace

        def fail_on_b(src, dst):
            if Path(dst).name == "b.py":
                raise OSError("simulated disk full")
            return real_replace(src, dst)

        with (
            mock.patch.object(workspaces.os, "replace", side_effect=fail_on_b),
            mock.patch.object(
                self.journal,
                "mark_undone",
                side_effect=RuntimeError("simulated journal rollback failure"),
            ),
        ):
            with self.assertRaises(OSError) as raised:
                self._apply({"a.py": ("A0\n", "A1\n"), "b.py": ("B0\n", "B1\n")})

        self.assertEqual((self.ws / "a.py").read_text(), "A0\n")
        self.assertEqual((self.ws / "b.py").read_text(), "B0\n")
        active = self._active()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].rel_path, "a.py")
        audit = self.journal.recent_audit(str(self.ws.resolve()), limit=10)
        self.assertTrue(any("FAILED:" in row["outcome"] for row in audit))
        notes = getattr(raised.exception, "__notes__", [])
        self.assertTrue(any("apply rollback encountered errors" in note for note in notes))


if __name__ == "__main__":
    unittest.main()
