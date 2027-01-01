"""Lane E item 5: MatrixDB locked reads, events_since, batch(); holo build is one transaction; helix store uses it."""

import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

import tests.harness._fixtures  # noqa: F401  (sys.path)
from tests.holo._fixtures import RECORDS_AT_3, FakeAtlas, make_index, paths
from kgirl.harness.holo import HoloStore
from kgirl.vessel.matrixdb import MatrixDB


def statements(db: MatrixDB) -> list[str]:
    seen: list[str] = []
    db._db._conn.set_trace_callback(lambda sql: seen.append(sql.strip().split()[0].upper() if sql.strip() else ""))
    return seen


class MatrixDBTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = MatrixDB(Path(self.tmp.name) / "m.db")
        self.db.create_entity("v")

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_events_since_returns_seq_and_decoded_payload_in_order(self):
        for i in range(4):
            self.db.append("v", "E_A" if i % 2 == 0 else "E_B", {"i": i})
        self.assertEqual(self.db.events_since("v", "E_A"), [(0, {"i": 0}), (2, {"i": 2})])   # default: everything
        self.assertEqual(self.db.events_since("v", "E_A", 1), [(2, {"i": 2})])
        self.assertEqual(self.db.events_since("v", "E_A", 3), [])
        with self.assertRaises(KeyError):
            self.db.events_since("nobody", "E_A")

    def test_batch_is_one_transaction_and_commits_together(self):
        seen = statements(self.db)
        with self.db.batch():
            for i in range(10):
                self.db.record("v", "gram", np.eye(3) * i, label=str(i))
                self.db.append("v", "E", {"i": i})
        self.assertEqual(seen.count("BEGIN"), 1)
        self.assertEqual(seen.count("COMMIT"), 1)
        self.assertEqual(len(self.db.events("v", "E")), 10)
        self.assertTrue(self.db.verify("v")["ok"])

    def test_without_batch_every_write_commits_on_its_own(self):
        seen = statements(self.db)
        for i in range(5):
            self.db.append("v", "E", {"i": i})
        self.assertEqual(seen.count("COMMIT"), 5)

    def test_a_failing_batch_is_rolled_back_whole(self):
        with self.assertRaises(RuntimeError):
            with self.db.batch():
                self.db.append("v", "E", {"i": 1})
                raise RuntimeError("boom")
        self.assertEqual(self.db.events("v", "E"), [])
        self.db.append("v", "E", {"i": 2})                    # the connection is usable afterwards
        self.assertEqual(len(self.db.events("v", "E")), 1)

    def test_nested_batches_share_the_outer_transaction(self):
        seen = statements(self.db)
        with self.db.batch():
            with self.db.batch():
                self.db.append("v", "E", {"i": 1})
            self.db.append("v", "E", {"i": 2})
        self.assertEqual((seen.count("BEGIN"), seen.count("COMMIT")), (1, 1))

    def test_a_reader_waits_for_a_batch_instead_of_seeing_half_of_it(self):
        inside, release, done = threading.Event(), threading.Event(), threading.Event()
        seen: list = []

        def writer():
            with self.db.batch():
                self.db.append("v", "E", {"i": 1})
                inside.set()
                release.wait(5)

        def reader():
            seen.append(len(self.db.events("v", "E")))
            done.set()

        w = threading.Thread(target=writer)
        w.start()
        inside.wait(5)
        r = threading.Thread(target=reader)
        r.start()
        self.assertFalse(done.wait(0.3), "a read ran inside another thread's open batch")
        release.set()
        w.join(5)
        r.join(5)
        self.assertEqual(seen, [1])


class HoloBatchTests(unittest.TestCase):
    def test_holo_build_issues_one_transaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            make_index(home)
            with HoloStore(home) as store:
                seen = statements(store.db)
                report = store.build_from_index(FakeAtlas(), *paths(home), per_cell=3)
            self.assertEqual(report["records"], RECORDS_AT_3)
            self.assertEqual(seen.count("BEGIN"), 1)
            self.assertEqual(seen.count("COMMIT"), 1)

    def test_a_second_build_is_unchanged_and_verifies(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            make_index(home)
            with HoloStore(home) as store:
                first = store.build_from_index(FakeAtlas(), *paths(home), per_cell=3)
                second = store.build_from_index(FakeAtlas(), *paths(home), per_cell=3)
                self.assertEqual(second["records"], 0)
                self.assertEqual(second["unchanged"], first["records"])
                self.assertTrue(all(store.db.verify(n)["ok"] for n in store.entities()))


class HelixStoreUsesEventsSinceTests(unittest.TestCase):
    def test_helix_store_no_longer_reaches_into_the_private_connection(self):
        src = (Path(__file__).resolve().parents[3] / "src/kgirl/harness/helix/store.py").read_text()
        self.assertNotIn("db._db", src)
        self.assertIn("events_since", src)


if __name__ == "__main__":
    unittest.main()
