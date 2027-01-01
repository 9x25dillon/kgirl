import os
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from kgirl.harness.agent_service.policy import CommandPolicy, check_porter_write
from tests.harness.test_agent_service import _make_porter_db
from kgirl.harness.agent_service.workspaces import JournalStore, WorkspaceRegistry

class SessionGuardTests(unittest.TestCase):
    def test_undo_requires_explicit_cross_session_override(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); target = root / "note.txt"; target.write_text("new")
            journal = JournalStore(root / "journal.db")
            journal.record_change(str(root), "note.txt", "old", "new",
                                  caller="a", session_id="s_a")
            registry = WorkspaceRegistry(journal, CommandPolicy(allow_safe_exec=False))
            refused = registry.undo_workspace(root, caller="b", session_id="s_b")
            self.assertIn("cross-session edit", refused)
            self.assertEqual(target.read_text(), "new")
            allowed = registry.undo_workspace(root, caller="b", session_id="s_b",
                                              allow_cross_session=True)
            self.assertIn("undid", allowed)
            self.assertEqual(target.read_text(), "old")
            audit = journal.recent_audit(str(root), limit=5)
            self.assertTrue(any("cross-session" in row["outcome"] for row in audit))
            journal.close()

class PorterFailClosedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = Path(self.tmp.name) / "project"
        self.workspace.mkdir()

    def _env(self, db: Path, **extra: str):
        values = {
            "AURIC_PORTER_DB": str(db),
            "KGIRL_IGNORE_PORTER": "0",
            "KGIRL_PORTER_FAIL_CLOSED": "0",
        }
        values.update(extra)
        return mock.patch.dict(os.environ, values, clear=False)

    def test_missing_db_preserves_advisory_default_but_denies_fail_closed(self):
        db = Path(self.tmp.name) / "missing.sqlite"
        with self._env(db):
            self.assertIsNone(check_porter_write(self.workspace, "src/new.py"))
            denied = CommandPolicy(fail_closed=True).check_porter_write(
                self.workspace, "src/new.py"
            )
        self.assertIn("fail-closed", denied)

    def test_corrupt_db_denies_when_fail_closed(self):
        db = Path(self.tmp.name) / "corrupt.sqlite"
        db.write_bytes(b"not a sqlite database")
        with self._env(db):
            denied = check_porter_write(
                self.workspace, "src/new.py", fail_closed=True
            )
        self.assertIn("fail-closed", denied)
        self.assertIn("database query failed", denied)

    def test_ignore_porter_does_not_bypass_fail_closed_mode(self):
        db = Path(self.tmp.name) / "missing.sqlite"
        with self._env(
            db,
            KGIRL_IGNORE_PORTER="1",
            KGIRL_PORTER_FAIL_CLOSED="1",
        ):
            denied = CommandPolicy().check_porter_write(self.workspace, "src/new.py")
        self.assertIn("fail-closed", denied)

    def test_fail_closed_distinguishes_claimed_and_unclaimed_paths(self):
        db = Path(self.tmp.name) / "porter.sqlite"
        _make_porter_db(
            db,
            project=str(self.workspace.resolve()),
            session_id="other-session",
            claim_path="src/claimed.py",
        )
        with self._env(db):
            policy = CommandPolicy(fail_closed=True)
            claimed = policy.check_porter_write(self.workspace, "src/claimed.py")
            unclaimed = policy.check_porter_write(self.workspace, "src/free.py")
        self.assertIn("claim conflict", claimed)
        self.assertIsNone(unclaimed)

    def test_malformed_directive_still_enforces_claims_in_advisory_and_denies_fail_closed(self):
        import sqlite3
        db = Path(self.tmp.name) / "porter.sqlite"
        _make_porter_db(
            db,
            project=str(self.workspace.resolve()),
            session_id="other-session",
            claim_path="src/claimed.py",
        )
        conn = sqlite3.connect(db)
        conn.execute(
            "INSERT INTO directives(project, kind, text, paths, via, created) VALUES (?, 'protect', 'bad', '{not-json', 'user', '2026-12-05T00:00:00+00:00')",
            (str(self.workspace.resolve()),),
        )
        conn.commit()
        conn.close()
        with self._env(db, AURIC_PORTER_TTL="not-a-float"):
            advisory = check_porter_write(self.workspace, "src/claimed.py")
            strict = check_porter_write(self.workspace, "src/free.py", fail_closed=True)
        self.assertIn("claim conflict", advisory)
        self.assertIn("fail-closed", strict)

    def test_command_policy_reads_fail_closed_env_dynamically(self):
        db = Path(self.tmp.name) / "missing.sqlite"
        with self._env(db, KGIRL_PORTER_FAIL_CLOSED="0"):
            policy = CommandPolicy()
            self.assertIsNone(policy.check_porter_write(self.workspace, "src/new.py"))
            with mock.patch.dict(os.environ, {"KGIRL_PORTER_FAIL_CLOSED": "1"}):
                denied = policy.check_porter_write(self.workspace, "src/new.py")
        self.assertIn("fail-closed", denied)


if __name__ == "__main__":
    unittest.main()
