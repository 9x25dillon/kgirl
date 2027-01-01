"""Lane E item 1: Soup correctness. One test per fix; each fails on the Wave 0 base."""

import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness.soup import CurationPolicy, Curator, Soup
from kgirl.harness.util import now


class SoupFixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "soup.db"
        self.soup = Soup(self.path)

    def tearDown(self):
        self.soup.close()
        self.tmp.cleanup()

    def test_reads_wait_for_an_open_write_transaction(self):
        inside, release, done = threading.Event(), threading.Event(), threading.Event()
        seen: list = []

        def writer():
            with self.soup._lock, self.soup.db:
                self.soup.db.execute("INSERT INTO fragments(kind, text, hash, created) VALUES ('note','half','h1',1)")
                inside.set()
                release.wait(5)

        def reader():
            seen.append([f.text for f in self.soup.all()])
            done.set()

        w = threading.Thread(target=writer)
        w.start()
        inside.wait(5)
        r = threading.Thread(target=reader)
        r.start()
        self.assertFalse(done.wait(0.3), "a read ran inside another thread's open transaction")
        release.set()
        w.join(5)
        r.join(5)
        self.assertEqual(seen, [["half"]])

    def test_retired_hash_collision_is_reactivated_not_dropped(self):
        fid = self.soup.add("never edit the tests to make them pass", kind="antipattern")
        self.soup.set_status(fid, "retired", "capacity")
        again = self.soup.add("never edit the tests to make them pass", kind="antipattern")
        self.assertEqual(again, fid)
        got = self.soup.get(fid)
        self.assertEqual(got.status, "active")
        self.assertEqual(got.support, 2)
        self.assertEqual(self.soup.recall("edit the tests", fallback=False).ids, [fid])

    def test_reactivated_as_staged_goes_back_to_review(self):
        fid = self.soup.add("a lesson", kind="abstraction")
        self.soup.set_status(fid, "retired")
        self.assertEqual(self.soup.add("a lesson", kind="abstraction", status="staged"), fid)
        self.assertEqual(self.soup.get(fid).status, "staged")

    def test_decay_skips_staged_rows(self):
        staged = self.soup.add("staged lesson", kind="abstraction", status="staged")
        live = self.soup.add("live lesson", kind="abstraction")
        self.soup.credit([staged, live], True, 4)
        self.soup.decay(0.5)
        self.assertAlmostEqual(self.soup.get(staged).wins, 4.0)
        self.assertAlmostEqual(self.soup.get(live).wins, 2.0)

    def test_forged_skills_wait_for_a_person(self):
        fid = self.soup.add("forged routine", kind="skill", source="forge", status="staged")
        self.soup.reinforce(fid)
        self.soup.credit([fid], True, 9)
        rep = Curator(self.soup, CurationPolicy(min_support=2, promote_lcb=0.4)).step()
        self.assertNotIn(fid, rep.promoted)
        self.assertEqual(self.soup.get(fid).status, "staged")

    def test_profile_fragments_are_never_evicted(self):
        profile = self.soup.add("the user prefers short answers", kind="note", tags="profile")
        others = [self.soup.add(f"loose note number {i} on topic {i * 11}", kind="note") for i in range(3)]
        for o in others:
            self.soup.credit([o], True, 5)          # the profile note has the weakest score
        Curator(self.soup, CurationPolicy(kind_caps={"note": 2})).step()
        self.assertEqual(self.soup.get(profile).status, "active")
        self.assertEqual(sum(self.soup.get(o).status == "retired" for o in others), 2)

    def test_eviction_ranks_by_last_credited_not_last_used(self):
        recalled = self.soup.add("often retrieved but never helpful rule", kind="abstraction")
        credited = self.soup.add("quietly helpful rule on another subject", kind="abstraction")
        self.soup.credit([recalled, credited], True, 1)
        old = now() - 90 * 86400
        self.soup.db.execute("UPDATE fragments SET last_credited=?, created=? WHERE id=?", (old, old, recalled))
        self.soup.db.execute("UPDATE fragments SET last_used=? WHERE id=?", (now(), recalled))   # recall just bumped it
        Curator(self.soup, CurationPolicy(kind_caps={"abstraction": 1})).step()
        self.assertEqual(self.soup.get(recalled).status, "retired")
        self.assertEqual(self.soup.get(credited).status, "active")

    def test_credit_sets_last_credited_and_recall_does_not(self):
        fid = self.soup.add("a rule about retries", kind="abstraction")
        self.assertIsNone(self.soup.get(fid).last_credited)
        self.soup.recall("rule about retries")
        self.assertIsNone(self.soup.get(fid).last_credited)
        self.soup.credit([fid], False)
        self.assertGreater(self.soup.get(fid).last_credited, 0)

    def test_old_database_gets_the_column(self):
        self.soup.close()
        con = sqlite3.connect(self.path)
        con.executescript("DROP TABLE fragments; CREATE TABLE fragments (id INTEGER PRIMARY KEY, kind TEXT NOT NULL,"
                          " text TEXT NOT NULL, tags TEXT DEFAULT '', source TEXT DEFAULT '', scope TEXT DEFAULT '*',"
                          " status TEXT NOT NULL DEFAULT 'active', support INTEGER DEFAULT 1, wins REAL DEFAULT 0,"
                          " losses REAL DEFAULT 0, uses INTEGER DEFAULT 0, created REAL, last_used REAL,"
                          " hash TEXT UNIQUE, data TEXT);")
        con.commit()
        con.close()
        self.soup = Soup(self.path)
        fid = self.soup.add("after the migration", kind="note")
        self.soup.credit([fid], True)
        self.assertGreater(self.soup.get(fid).last_credited, 0)

    def test_kind_caps_are_per_kind(self):
        eps = [self.soup.add(f"episode summary {i} about thing {i * 13}", kind="episode") for i in range(5)]
        facts = [self.soup.add(f"fact {i} about thing {i * 17}", kind="fact") for i in range(3)]
        rep = Curator(self.soup, CurationPolicy(kind_caps={"episode": 2, "fact": 10})).step()
        self.assertEqual(len(rep.retired), 3)
        self.assertTrue(set(rep.retired) <= set(eps))
        self.assertEqual(sum(self.soup.get(e).status == "active" for e in eps), 2)
        self.assertTrue(all(self.soup.get(f).status == "active" for f in facts))


if __name__ == "__main__":
    unittest.main()
