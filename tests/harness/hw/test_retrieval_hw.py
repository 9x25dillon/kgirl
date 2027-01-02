"""Lane B retrieval items: shared RAM index, pipe locks, repo filtering before fusion. Offline; fakes only."""
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from kgirl.harness.atlas import retrieval
from kgirl.harness.atlas.chunks import _build, build as build_chunks
from kgirl.harness.atlas.retrieval import ChunkIndex, Retriever, SqlPipe, VectorPipe, shared_chunks
from kgirl.harness.atlas.vectors import Matrix, build as build_matrix, write_matrix

DIM = 32


def fake_embed(texts):
    """Deterministic bag of hashed words; zlib-free so it does not depend on PYTHONHASHSEED."""
    out = np.zeros((len(texts), DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in t.lower().replace(":", " ").split():
            seed = sum(ord(c) * (31 ** n) for n, c in enumerate(w)) % (2 ** 32)
            out[i] += np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return out


def make_index(dir_: Path, name: str, files: dict[str, str], repo: str = "demo"):
    src = dir_ / f"src-{name}"
    src.mkdir()
    for rel, text in files.items():
        (src / rel).write_text(text)
    db, mx = dir_ / f"{name}.db", dir_ / f"{name}.kgvm"
    build_chunks(src, db, repo)
    build_matrix(db, mx, fake_embed, model="fake")
    return db, mx


class Tmp(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class SharedIndexTests(Tmp):
    def test_second_call_returns_the_same_object(self):
        db, mx = make_index(self.dir, "a", {"a.py": "def zebra():\n    return 1\n"})
        first = shared_chunks(db, mx)
        self.assertIsInstance(first, ChunkIndex)
        self.assertIs(shared_chunks(db, mx), first)
        self.assertIs(shared_chunks(db), first)  # matrix defaults to the same name with .kgvm

    def test_default_matrix_name_is_the_db_name_with_kgvm(self):
        db, mx = make_index(self.dir, "all-repos", {"a.py": "def zebra():\n    return 1\n"})
        self.assertEqual(shared_chunks(db).matrix_path, mx)

    def test_replacing_the_files_gives_a_new_index(self):
        db, mx = make_index(self.dir, "a", {"a.py": "def zebra():\n    return 1\n"})
        first = shared_chunks(db, mx)
        self.assertFalse(first.stale())
        db2, mx2 = make_index(self.dir, "b", {"a.py": "def yak():\n    return 2\n"})
        os.replace(db2, db)   # a rebuild writes a new file and renames it over the old one
        os.replace(mx2, mx)
        self.assertTrue(first.stale())
        second = shared_chunks(db, mx)
        self.assertIsNot(second, first)
        self.assertIs(shared_chunks(db, mx), second)
        self.assertEqual(second.keyword_ids("yak", 5), second.keyword_ids("yak", 5))
        self.assertTrue(second.keyword_ids("yak", 5))
        self.assertEqual(first.keyword_ids("yak", 5), [])   # the old object still answers from its own copy

    def test_missing_files_give_none(self):
        self.assertIsNone(shared_chunks(self.dir / "nope.db"))
        db, mx = make_index(self.dir, "a", {"a.py": "def zebra():\n    return 1\n"})
        mx.unlink()
        self.assertIsNone(shared_chunks(db, mx))

    def test_database_is_a_copy_in_ram_and_matrix_is_mapped(self):
        db, mx = make_index(self.dir, "a", {"a.py": "def zebra():\n    return 1\n"})
        idx = shared_chunks(db, mx)
        db.unlink()  # the in-memory copy does not need the file any more
        self.assertGreaterEqual(idx.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0], 1)
        self.assertEqual(idx.db.execute("PRAGMA database_list").fetchone()[2], "")
        self.assertIsInstance(idx.matrix.bits.base, np.memmap)

    def test_a_shared_retriever_picks_up_a_rebuild(self):
        db, mx = make_index(self.dir, "a", {"a.py": "def zebra():\n    return 1\n"})
        r = Retriever(db, mx, embed=fake_embed, shared=True)
        self.addCleanup(r.close)
        self.assertEqual(r.search("zebra")[0].path, "a.py")
        db2, mx2 = make_index(self.dir, "b", {"b.py": "def yak():\n    return 2\n"})
        os.replace(db2, db)
        os.replace(mx2, mx)
        self.assertEqual(r.search("yak")[0].path, "b.py")
        r.close()
        self.assertEqual(shared_chunks(db, mx).db.execute("SELECT COUNT(*) FROM meta").fetchone()[0] > 0, True)

    def test_from_env_discovers_the_index_under_home_and_env_wins(self):
        home = self.dir / "home"
        (home / "chunks" / "all").mkdir(parents=True)
        db, mx = make_index(self.dir, "x", {"a.py": "def zebra():\n    return 1\n"})
        shutil.copy(db, home / "chunks/all/all-repos.db")
        shutil.copy(mx, home / "chunks/all/all-repos.kgvm")
        saved = {k: os.environ.pop(k, None) for k in ("KGIRL_CHUNKS_DB", "KGIRL_MATRIX", "KGIRL_ROUTER_SSH")}
        self.addCleanup(lambda: [os.environ.__setitem__(k, v) for k, v in saved.items() if v is not None])
        self.assertIsNone(Retriever.from_env())                  # no home, no env: off, as before
        r = Retriever.from_env(home)
        self.assertIsNotNone(r)
        self.addCleanup(r.close)
        self.assertIsNone(r.vector_cmd)                          # the router is never discovered
        self.assertEqual(r._paths[0], home / "chunks/all/all-repos.db")
        os.environ["KGIRL_CHUNKS_DB"] = ""
        self.addCleanup(os.environ.pop, "KGIRL_CHUNKS_DB", None)
        self.assertIsNone(Retriever.from_env(home))              # an explicit empty value turns it off
        os.environ["KGIRL_CHUNKS_DB"], os.environ["KGIRL_MATRIX"] = str(db), str(mx)
        self.addCleanup(os.environ.pop, "KGIRL_MATRIX", None)
        r2 = Retriever.from_env(home)
        self.addCleanup(r2.close)
        self.assertEqual(r2._paths[0], db)                        # the caller's files, not the home's

    def test_from_env_with_nothing_under_home_is_none(self):
        saved = {k: os.environ.pop(k, None) for k in ("KGIRL_CHUNKS_DB", "KGIRL_MATRIX")}
        self.addCleanup(lambda: [os.environ.__setitem__(k, v) for k, v in saved.items() if v is not None])
        self.assertIsNone(Retriever.from_env(self.dir / "empty-home"))


FAKE_SQL = r"""
import json, sys, time
for line in sys.stdin:
    line = line.strip()
    if line.startswith("SELECT '__KGIRL_END__'"):
        print('[{"s": "__KGIRL_END__"}]', flush=True)
    elif line == "SELECT 1 AS ok;":
        print('[{"ok": 1}]', flush=True)
    else:
        time.sleep(0.003)
        print(json.dumps([{"echo": line}]), flush=True)
"""

FAKE_VEC = r"""
import os, struct, sys, time
r, w = sys.stdin.buffer, sys.stdout.buffer
w.write(struct.pack("<III", 0x5244474B, 4, 8)); w.flush()
while True:
    req = r.read(12)
    if len(req) < 12:
        break
    qb, qv = r.read(1), r.read(8)
    w.write(struct.pack("<III", 0x5352474B, 1, 0)); w.flush()
    time.sleep(0.003)     # the response body arrives later than its header
    w.write(struct.pack("<Ii", qb[0], 7)); w.flush()
"""


class PipeLockTests(unittest.TestCase):
    THREADS, ROUNDS = 8, 25

    def hammer(self, call):
        bad, errors = [], []

        def work(n):
            try:
                for j in range(self.ROUNDS):
                    got = call(n, j)
                    if got != (n, j):
                        bad.append(((n, j), got))
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

        threads = [threading.Thread(target=work, args=(n,)) for n in range(self.THREADS)]
        [t.start() for t in threads]
        [t.join(30) for t in threads]
        self.assertEqual(errors, [])
        self.assertEqual(bad, [])

    def test_sql_pipe_replies_never_cross_between_threads(self):
        pipe = SqlPipe([sys.executable, "-c", FAKE_SQL])
        self.addCleanup(pipe.close)

        def call(n, j):
            rows = pipe.query(f"SELECT 'q-{n}-{j}'", 10.0)
            _, a, b = rows[0]["echo"].split("'")[1].split("-")
            return int(a), int(b)

        self.hammer(call)

    def test_vector_pipe_replies_never_cross_between_threads(self):
        pipe = VectorPipe([sys.executable, "-c", FAKE_VEC])
        self.addCleanup(pipe.close)
        self.assertEqual((pipe.count, pipe.dim), (4, 8))

        def call(n, j):
            # the id the daemon answers with is the first query byte, so it names the asker
            first = n * 25 + j
            hits = pipe.search(bytes([first]), bytes(8), 1, 10, 10.0)
            return divmod(hits[0][0], 25)

        self.hammer(call)

    def test_a_closed_pipe_raises_remote_error_not_a_crash(self):
        pipe = SqlPipe([sys.executable, "-c", FAKE_SQL])
        pipe.close()
        with self.assertRaises(retrieval.RemoteError):
            pipe.query("SELECT 2", 1.0)

    def test_a_thread_failing_on_an_old_pipe_does_not_drop_the_new_one(self):
        db_dir = tempfile.TemporaryDirectory()
        self.addCleanup(db_dir.cleanup)
        db, mx = make_index(Path(db_dir.name), "a", {"a.py": "def zebra():\n    return 1\n"})
        r = Retriever(db, mx, embed=fake_embed, sql_cmd=[sys.executable, "-c", FAKE_SQL], retry_after=0)
        self.addCleanup(r.close)
        old = SqlPipe([sys.executable, "-c", FAKE_SQL])
        new = SqlPipe([sys.executable, "-c", FAKE_SQL])
        self.addCleanup(new.close)
        r._sql = new
        r._drop("sql", "_sql", only=old)    # the stale holder's failure report
        self.assertIs(r._sql, new)
        old.close()


class RepoFilterTests(Tmp):
    def build(self):
        big = [(f"f{i}.py", f"def needle_{i}():\n    return 'needle needle needle {i}'\n", "python")
               for i in range(30)]
        small = [("s.py", "def lonely():\n    return 'a single needle here'\n", "python"),
                 ("t.py", "def other():\n    return 'unrelated words only'\n", "python")]
        db, mx = self.dir / "all.db", self.dir / "all.kgvm"
        _build(db, [("big", iter(big)), ("small", iter(small))], {"repo": "all", "head": "{}"})
        build_matrix(db, mx, fake_embed, model="fake")
        return db, mx

    def test_a_repo_whose_hits_rank_below_the_top_still_comes_back(self):
        db, mx = self.build()
        r = Retriever(db, mx, embed=fake_embed, candidates=10)
        self.addCleanup(r.close)
        everything = r.search("needle needle needle", limit=5)
        self.assertTrue(everything and all(h.repo == "big" for h in everything))  # the trap: no "small" in the top
        got = r.search("needle", limit=5, repo="small")
        self.assertTrue(got)
        self.assertEqual({h.repo for h in got}, {"small"})
        self.assertEqual(got[0].path, "s.py")

    def test_both_searches_are_limited_before_fusion(self):
        db, mx = self.build()
        r = Retriever(db, mx, embed=fake_embed, candidates=10)
        self.addCleanup(r.close)
        ix = r.index
        kw = r.keyword_ids("needle", 10, "small")
        vec = r.vector_ids("needle", 10, "small")
        small = {row[0] for row in ix.db.execute("SELECT id FROM chunks WHERE repo = 'small'")}
        self.assertTrue(kw and set(kw) <= small)
        self.assertEqual(set(vec), small)            # all of the repo's rows, though big ranks above it globally
        self.assertEqual(r.info.vector_backend, "local")

    def test_unknown_repo_and_no_repo(self):
        db, mx = self.build()
        r = Retriever(db, mx, embed=fake_embed, candidates=10)
        self.addCleanup(r.close)
        self.assertEqual(r.search("needle", repo="nope"), [])
        self.assertTrue(r.search("needle"))

    @unittest.skipUnless(shutil.which("sqlite3"), "needs the sqlite3 shell")
    def test_the_router_keyword_query_carries_the_repo_too(self):
        db, mx = self.build()
        r = Retriever(db, mx, embed=fake_embed, candidates=10,
                      sql_cmd=["sqlite3", "-batch", "-readonly", "-json", str(db)])
        self.addCleanup(r.close)
        got = r.search("needle", limit=5, repo="small")
        self.assertEqual(r.info.keyword_backend, "router")
        self.assertEqual({h.repo for h in got}, {"small"})
        self.assertEqual(got[0].path, "s.py")

    def test_matrix_allow_equals_the_global_ranking_filtered(self):
        rng = np.random.default_rng(3)
        vecs = rng.standard_normal((200, 64)).astype(np.float32)
        ids = list(range(100, 300))
        path = self.dir / "m.kgvm"
        write_matrix(path, ids, vecs, "demo")
        m = Matrix(path)
        allow = np.asarray(ids[::3])
        for q in vecs[:10]:
            bits, vals = m.encode_query(q)
            full = [h for h in m.search(bits, vals, 200, 200) if h[0] in set(allow.tolist())]
            self.assertEqual(m.search(bits, vals, 20, 200, allow=allow), full[:20])
        bits, vals = m.encode_query(vecs[0])
        self.assertEqual(m.search(bits, vals, 5, 50, allow=np.asarray([], dtype=np.int64)), [])


if __name__ == "__main__":
    unittest.main()
