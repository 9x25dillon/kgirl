"""Assistant turns hybrid retrieval on by itself when the index sits under its home. Offline."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kgirl.harness.assistant import Assistant
from kgirl.harness.atlas.chunks import build as build_chunks
from kgirl.harness.atlas.vectors import build as build_matrix

from tests.harness.hw.test_retrieval_hw import fake_embed


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        repo = self.dir / "repo"
        repo.mkdir()
        (repo / "a.py").write_text("def parseHTTPResponse(raw):\n    return decode_gzip_body(raw)\n")
        self.repo = repo
        self.home = self.dir / "home"
        d = self.home / "chunks" / "all"
        d.mkdir(parents=True)
        build_chunks(repo, d / "all-repos.db", "demo")
        build_matrix(d / "all-repos.db", d / "all-repos.kgvm", fake_embed, model="fake")
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for k in ("KGIRL_CHUNKS_DB", "KGIRL_MATRIX", "KGIRL_ROUTER_SSH"):
            os.environ.pop(k, None)

    def make(self):
        a = Assistant(home=self.home, trace=False)
        self.addCleanup(a.close)
        return a

    def test_index_under_home_is_found_without_any_env(self):
        a = self.make()
        self.assertIsNotNone(a.retriever)
        self.assertIsNone(a.retriever.vector_cmd)   # never the router
        a.retriever.embed = fake_embed
        a.index([str(self.repo)])
        context, cites = a.context_pack("gzip body")
        self.assertIn("demo:a.py:1", cites)

    def test_env_set_to_empty_turns_it_off(self):
        os.environ["KGIRL_CHUNKS_DB"] = ""
        self.assertIsNone(self.make().retriever)

    def test_env_files_win_over_the_home_index(self):
        other = self.dir / "other"
        other.mkdir()
        db, mx = other / "o.db", other / "o.kgvm"
        shutil.copy(self.home / "chunks/all/all-repos.db", db)
        shutil.copy(self.home / "chunks/all/all-repos.kgvm", mx)
        os.environ["KGIRL_CHUNKS_DB"], os.environ["KGIRL_MATRIX"] = str(db), str(mx)
        self.assertEqual(self.make().retriever._paths[0], db)

    def test_no_index_means_no_retriever(self):
        shutil.rmtree(self.home / "chunks")
        self.assertIsNone(self.make().retriever)

    def test_a_damaged_index_does_not_stop_the_assistant(self):
        (self.home / "chunks/all/all-repos.kgvm").write_bytes(b"not a matrix")
        self.assertIsNone(self.make().retriever)

    def test_the_repo_reaches_the_retriever(self):
        a = self.make()
        a.retriever.embed = fake_embed
        a.index([str(self.repo)])
        seen = []
        real = a.retriever.search
        a.retriever.search = lambda q, limit=8, repo=None: (seen.append(repo), real(q, limit, repo))[1]
        a.context_pack("gzip body", repo="demo")
        self.assertEqual(seen, ["demo"])


if __name__ == "__main__":
    unittest.main()
