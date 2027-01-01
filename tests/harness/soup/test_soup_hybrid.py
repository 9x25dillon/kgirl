"""Lane E item 2: Soup hybrid recall (keyword + vector, equal-weight RRF) with a fake embedder."""

import tempfile
import unittest
from pathlib import Path

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness.soup import Soup
from kgirl.harness.soup.curator import DEFAULT_KIND_CAPS
from kgirl.harness.soup.pool import KINDS
from tests.harness.soup.fakes import DownEmbedder, FakeEmbedder


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "soup.db"

    def tearDown(self):
        self.tmp.cleanup()

    def test_vector_finds_what_keywords_miss(self):
        plain = Soup(self.path)
        a = plain.add("the automobile needs a new gearbox", kind="fact")
        plain.add("rotate the logs every night", kind="fact")
        self.assertEqual(plain.recall("car", fallback=False).ids, [])      # no shared word
        plain.close()
        soup = Soup(self.path, embed=FakeEmbedder())
        self.assertEqual(soup.backfill_vectors(soup.embed), 2)
        self.assertEqual(soup.recall("car", fallback=False).ids, [a])
        soup.close()

    def test_write_embeds_lazily_and_uses_document_prefix(self):
        emb = FakeEmbedder()
        soup = Soup(self.path, embed=emb)
        fid = soup.add("the vehicle was fixed", kind="fact")
        self.assertEqual(emb.calls[0], ["search_document: the vehicle was fixed"])
        self.assertEqual(soup.vector_count(), 1)
        soup.add("the vehicle was fixed", kind="fact")           # a reinforce: no second embedding
        self.assertEqual(len(emb.calls), 1)
        soup.recall("car")
        self.assertEqual(emb.calls[-1], ["search_query: car"])
        self.assertTrue(soup.get(fid))
        soup.close()

    def test_backfill_counts_only_missing_and_batches(self):
        soup = Soup(self.path)
        for i in range(5):
            soup.add(f"fragment {i} about cash and funds {i * 7}", kind="fact")
        emb = FakeEmbedder()
        self.assertEqual(soup.backfill_vectors(emb, batch=2), 5)
        self.assertEqual([len(c) for c in emb.calls], [2, 2, 1])
        self.assertEqual(soup.backfill_vectors(emb, batch=2), 0)
        soup.close()

    def test_an_embedder_that_is_down_never_loses_a_memory(self):
        soup = Soup(self.path, embed=DownEmbedder())
        fid = soup.add("a note written while the embedder is down", kind="note")
        self.assertIsNotNone(soup.get(fid))
        self.assertEqual(soup.vector_count(), 0)
        self.assertEqual(soup.recall("note written embedder", fallback=False).ids, [fid])  # keyword still works
        soup.close()

    def test_rrf_gives_equal_weight_so_a_both_list_hit_wins(self):
        soup = Soup(self.path, embed=FakeEmbedder())
        both = soup.add("the car bug is fixed", kind="fact")                  # keyword "car"/"bug" and vector
        kw_only = soup.add("car wash opening hours posted on the door", kind="fact")
        vec_only = soup.add("the automobile defect was fixed", kind="fact")
        ids = soup.recall("car bug", budget_tokens=500, diversity=1.1, fallback=False).ids
        self.assertEqual(ids[0], both)
        self.assertIn(vec_only, ids)       # not down-weighted out of the result
        self.assertIn(kw_only, ids)
        soup.close()

    def test_vector_hits_respect_scope_and_status(self):
        soup = Soup(self.path, embed=FakeEmbedder())
        keep = soup.add("the automobile is parked", kind="fact", scope="a")
        soup.add("the vehicle is parked", kind="fact", scope="b")
        soup.add("the automobile is staged", kind="fact", scope="a", status="staged")
        self.assertEqual(soup.recall("car", scope="a", fallback=False).ids, [keep])
        soup.close()

    def test_kind_caps_table_covers_every_kind_once(self):
        self.assertEqual(set(DEFAULT_KIND_CAPS), set(KINDS))
        self.assertTrue(all(v > 0 for v in DEFAULT_KIND_CAPS.values()))


if __name__ == "__main__":
    unittest.main()
