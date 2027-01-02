"""Lane E item 7: Holo centroid routing as a pre-filter over hybrid chunk search (never a re-weighting)."""

import os
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import numpy as np

import tests.harness._fixtures  # noqa: F401  (sys.path)
from tests.holo._fixtures import ALPHA, FakeAtlas, make_index, paths
from kgirl.harness.holo import HoloError, HoloStore, rank_repos, routed_search


@dataclass(frozen=True)
class Hit:
    id: int
    repo: str
    score: float


class FakeIndex:
    """What routed_search needs of Lane B's index: `search(query, limit)` and an `embed`."""

    def __init__(self, hits, vec):
        self.hits, self.vec, self.limits = hits, vec, []

    def embed(self, texts):
        return np.vstack([self.vec for _ in texts])

    def search(self, query, limit=8):
        self.limits.append(limit)
        return self.hits[:limit]


class RoutingCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for key in ("KGIRL_CHUNKS_DB", "KGIRL_MATRIX", "KGIRL_HOME"):
            os.environ.pop(key, None)
        home = Path(self.tmp.name) / "home"
        self.vecs = make_index(home)
        self.store = HoloStore(home)
        self.addCleanup(self.store.close)
        self.store.build_from_index(FakeAtlas(), *paths(home), per_cell=None)
        self.alpha_vec, self.beta_vec = self.vecs[0], self.vecs[ALPHA]

    def mixed(self, n=12):
        """Search output with alpha and beta hits interleaved, best score first."""
        return [Hit(i, "alpha" if i % 2 == 0 else "beta", 1.0 - i / 100) for i in range(n)]


class RankRepos(RoutingCase):
    def test_a_vector_ranks_its_own_repo_first(self):
        self.assertEqual(rank_repos(self.store, self.alpha_vec)[0][0], "alpha")
        self.assertEqual(rank_repos(self.store, self.beta_vec)[0][0], "beta")

    def test_text_queries_use_the_given_embedder_with_the_query_prefix(self):
        seen = []

        def embed(texts):
            seen.extend(texts)
            return np.vstack([self.beta_vec for _ in texts])

        self.assertEqual(rank_repos(self.store, "where is the thing", embed=embed)[0][0], "beta")
        self.assertEqual(seen, ["search_query: where is the thing"])

    def test_only_repos_with_a_centroid_are_ranked(self):
        names = [n for n, _ in rank_repos(self.store, self.alpha_vec)]
        self.assertEqual(sorted(names), ["alpha", "beta"])          # gamma has no chunks, so no centroid


class RoutedSearch(RoutingCase):
    def test_a_filter_not_a_reweighting(self):
        idx = FakeIndex(self.mixed(), self.alpha_vec)
        out = routed_search(self.store, "q", 4, top=1, index=idx)
        self.assertTrue(out["routed"])
        self.assertEqual(out["repos"], ["alpha"])
        full = [h for h in idx.hits if h.repo == "alpha"]
        self.assertEqual(out["hits"], full[:4])                      # same hits, same scores, same order
        self.assertEqual(idx.limits, [16])                           # asked wide, once

    def test_too_few_hits_in_the_shortlist_falls_back_to_the_full_result(self):
        hits = [Hit(i, "beta", 1.0 - i / 100) for i in range(10)] + [Hit(99, "alpha", 0.1)]
        idx = FakeIndex(hits, self.alpha_vec)
        out = routed_search(self.store, "q", 4, top=1, index=idx)
        self.assertFalse(out["routed"])
        self.assertEqual(out["hits"], hits[:4])
        self.assertIn("full search", out["reason"])

    def test_top_two_of_two_repos_keeps_everything(self):
        idx = FakeIndex(self.mixed(), self.alpha_vec)
        out = routed_search(self.store, "q", 5, top=2, index=idx)
        self.assertEqual(out["hits"], idx.hits[:5])

    def test_no_index_means_no_hits_and_no_routing(self):
        with mock.patch("kgirl.harness.holo.infer.shared_chunks", return_value=None):
            out = routed_search(self.store, "q", 3)
        self.assertEqual((out["hits"], out["routed"]), ([], False))

    def test_the_default_index_is_shared_chunks(self):
        idx = FakeIndex(self.mixed(), self.alpha_vec)
        with mock.patch("kgirl.harness.holo.infer.shared_chunks", return_value=idx):
            out = routed_search(self.store, "q", 3, top=1)
        self.assertTrue(out["routed"])

    def test_a_down_embedder_degrades_to_the_plain_search(self):
        def down(texts):
            raise OSError("embedder down")

        idx = FakeIndex(self.mixed(), self.alpha_vec)
        out = routed_search(self.store, "q", 3, top=1, index=idx, embed=down)
        self.assertEqual((out["hits"], out["routed"]), (idx.hits[:3], False))

    def test_an_unbuilt_store_degrades_to_the_plain_search(self):
        with tempfile.TemporaryDirectory() as tmp, HoloStore(Path(tmp)) as empty:
            idx = FakeIndex(self.mixed(), self.alpha_vec)
            out = routed_search(empty, "q", 3, index=idx)
            self.assertEqual((out["hits"], out["routed"]), (idx.hits[:3], False))
            with self.assertRaises(HoloError):
                rank_repos(empty, self.alpha_vec)


if __name__ == "__main__":
    unittest.main()
