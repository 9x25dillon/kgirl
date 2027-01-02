"""Atlas store: every read under the lock, and read_source refuses secrets."""
import tempfile
import threading
import unittest
from pathlib import Path

from kgirl.harness.atlas.store import Atlas, SecretFileError, _LockedDB, _Rows

GITHUB_TOKEN = "ghp_" + "a1B2c3D4e5F6" * 4  # shaped like a token; not a real one


class Tmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.repo = self.dir / "repo"
        self.repo.mkdir()
        (self.repo / "a.py").write_text("def alpha():\n    return 1\n")
        (self.repo / "b.py").write_text("def beta():\n    return 2\n")
        self.atlas = Atlas(self.dir / "atlas.db")
        self.addCleanup(self.atlas.close)
        self.atlas.ingest(self.repo, "demo")


class LockedReadTests(Tmp):
    def test_db_is_the_locked_wrapper_and_results_are_plain_rows(self):
        self.assertIsInstance(self.atlas.db, _LockedDB)
        res = self.atlas.db.execute("SELECT name FROM repos")
        self.assertIsInstance(res, _Rows)
        self.assertEqual([r["name"] for r in res], ["demo"])
        self.assertEqual(res.fetchone()["name"], "demo")
        self.assertEqual(len(res.fetchall()), 1)

    def test_a_read_waits_for_a_writer_holding_the_lock(self):
        got, started = [], threading.Event()
        with self.atlas._lock:
            def reader():
                started.set()
                got.append(self.atlas.repos())
            t = threading.Thread(target=reader)
            t.start()
            started.wait(2)
            t.join(0.2)
            self.assertTrue(t.is_alive(), "a reader must not run inside another thread's critical section")
        t.join(5)
        self.assertEqual([r["name"] for r in got[0]], ["demo"])

    def test_concurrent_search_and_ingest_do_not_raise(self):
        errors = []

        def reads():
            try:
                for _ in range(40):
                    self.atlas.search("alpha")
                    self.atlas.repos()
                    self.atlas.outline("demo", "a.py")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        def writes():
            try:
                for i in range(6):
                    (self.repo / "c.py").write_text(f"def gamma_{i}():\n    return {i}\n")
                    self.atlas.ingest(self.repo, "demo")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        threads = [threading.Thread(target=reads) for _ in range(4)] + [threading.Thread(target=writes)]
        [t.start() for t in threads]
        [t.join(60) for t in threads]
        self.assertEqual(errors, [])

    def test_transactions_still_commit_and_roll_back(self):
        with self.atlas._lock, self.atlas.db:
            self.atlas.db.execute("UPDATE repos SET origin = 'x' WHERE name = 'demo'")
        self.assertEqual(self.atlas.db.execute("SELECT origin FROM repos").fetchone()["origin"], "x")
        with self.assertRaises(RuntimeError):
            with self.atlas._lock, self.atlas.db:
                self.atlas.db.execute("UPDATE repos SET origin = 'y' WHERE name = 'demo'")
                raise RuntimeError("abort")
        self.assertEqual(self.atlas.db.execute("SELECT origin FROM repos").fetchone()["origin"], "x")


class ReadSourceSecretTests(Tmp):
    def test_a_normal_file_reads(self):
        self.assertIn("def alpha", self.atlas.read_source("demo", "a.py"))

    def test_a_file_that_gained_a_secret_after_indexing_is_refused(self):
        (self.repo / "a.py").write_text(f"TOKEN = '{GITHUB_TOKEN}'\ndef alpha():\n    return 1\n")
        for exc in (SecretFileError, PermissionError, ValueError):
            with self.subTest(exc=exc), self.assertRaises(exc) as cm:
                self.atlas.read_source("demo", "a.py")
            self.assertIn("GitHub token", str(cm.exception))
            self.assertNotIn(GITHUB_TOKEN, str(cm.exception))

    def test_the_whole_file_is_checked_not_just_the_requested_lines(self):
        (self.repo / "a.py").write_text("def alpha():\n    return 1\n" + "# pad\n" * 200 + f"KEY = '{GITHUB_TOKEN}'\n")
        with self.assertRaises(SecretFileError):
            self.atlas.read_source("demo", "a.py", 1, 3)

    def test_an_unindexed_secret_named_file_stays_not_found(self):
        (self.repo / "credentials.json").write_text("{}")
        self.atlas.ingest(self.repo, "demo")
        # json is not an indexed language, so it never gets a row: unindexed stays a plain FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            self.atlas.read_source("demo", "credentials.json")


if __name__ == "__main__":
    unittest.main()
