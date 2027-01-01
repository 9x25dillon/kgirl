"""Lane E item 9: soup/evolve_link.py: a MAP-Elites archive into staged Soup fragments, and seeds back out."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.evolve.mapelites import Descriptor, Evaluation, MapElites
from kgirl.evolve.space import Param, Space
from kgirl.harness.soup import CurationPolicy, Curator, Soup
from kgirl.harness.soup.evolve_link import archive_to_soup, seeds_from_soup


def small_archive() -> MapElites:
    space = Space([Param("a", 0, 1), Param("b", 0, 1)])

    def evaluate(X):
        return [Evaluation(float(1 - abs(x[0] - 0.5)), (float(x[0]), float(x[1])), {"note": "ok", "big": [1, 2]})
                for x in X]

    return MapElites(space, evaluate, [Descriptor("a", 0, 1, 4), Descriptor("b", 0, 1, 4)], init=24, batch=8).run(3)


class EvolveLink(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.soup = Soup(Path(self.tmp.name) / "soup.db")
        self.me = small_archive()

    def tearDown(self):
        self.soup.close()
        self.tmp.cleanup()

    def test_elites_are_stored_staged_best_first_with_their_genome(self):
        ids = archive_to_soup(self.me, self.soup)
        self.assertEqual(len(ids), len(self.me.archive))
        frags = [self.soup.get(i) for i in ids]
        self.assertTrue(all(f.status == "staged" and f.kind == "skill" for f in frags))
        fits = [json.loads(f.data)["fitness"] for f in frags]
        self.assertEqual(fits, sorted(fits, reverse=True))
        best = self.me.champion()
        d = json.loads(frags[0].data)
        self.assertEqual(d["x"], [round(float(v), 6) for v in best.x])
        self.assertEqual(d["info"], {"note": "ok"})                  # only scalar info is kept
        self.assertFalse(self.soup.recall("evolved candidate", fallback=False).fragments)   # staged: not recalled

    def test_storing_twice_adds_nothing_and_does_not_reinforce(self):
        first = archive_to_soup(self.me, self.soup)
        second = archive_to_soup(self.me, self.soup)
        self.assertEqual(first, second)
        self.assertEqual(len(self.soup.all(kind="skill")), len(first))
        self.assertTrue(all(self.soup.get(i).support == 1 for i in first))

    def test_min_fitness_and_kind(self):
        cut = sorted(e.fitness for e in self.me.archive.values())[len(self.me.archive) // 2]
        ids = archive_to_soup(self.me, self.soup, kind="note", min_fitness=cut)
        self.assertTrue(0 < len(ids) < len(self.me.archive))
        self.assertTrue(all(self.soup.get(i).kind == "note" for i in ids))
        with self.assertRaises(ValueError):
            archive_to_soup(self.me, self.soup, kind="bogus")

    def test_a_dict_or_list_of_elites_works_too(self):
        ids = archive_to_soup(self.me.archive, self.soup)
        self.assertEqual(ids, archive_to_soup(list(self.me.archive.values()), self.soup))

    def test_only_a_person_promotes_them(self):
        ids = archive_to_soup(self.me, self.soup)
        for i in ids:
            self.soup.reinforce(i)
            self.soup.credit([i], True, 9)
        rep = Curator(self.soup, CurationPolicy(min_support=2, promote_lcb=0.4)).step()
        self.assertFalse(set(ids) & set(rep.promoted))

    def test_seeds_come_only_from_promoted_fragments(self):
        ids = archive_to_soup(self.me, self.soup)
        self.assertEqual(seeds_from_soup(self.soup, 5), [])
        for i in ids[:3]:
            self.soup.set_status(i, "active", "promoted by user")
        seeds = seeds_from_soup(self.soup, 10)
        self.assertEqual(sorted(s["id"] for s in seeds), sorted(ids[:3]))
        self.assertTrue(all(len(s["x"]) == 2 and set(s) >= {"fitness", "behavior", "cell", "utility"} for s in seeds))

    def test_more_candidates_than_asked_is_a_deterministic_draw(self):
        ids = archive_to_soup(self.me, self.soup)
        for i in ids:
            self.soup.set_status(i, "active")
        a = seeds_from_soup(self.soup, 4)
        b = seeds_from_soup(self.soup, 4)
        self.assertEqual(len(a), 4)
        self.assertEqual([s["id"] for s in a], [s["id"] for s in b])
        self.assertEqual(len({s["id"] for s in a}), 4)
        self.assertEqual(seeds_from_soup(self.soup, 0), [])

    def test_credit_makes_a_seed_likelier(self):
        ids = archive_to_soup(self.me, self.soup)
        for i in ids:
            self.soup.set_status(i, "active")
        self.soup.credit([ids[-1]], True, 40)                       # one clearly better-credited fragment
        hits = sum(ids[-1] in [s["id"] for s in seeds_from_soup(self.soup, 3)] for _ in range(1))
        self.assertEqual(hits, 1)

    def test_unreadable_data_is_ignored(self):
        self.soup.add("evolved junk", kind="skill", source="evolve_link", data="{not json", status="active")
        self.assertEqual(seeds_from_soup(self.soup, 3), [])


if __name__ == "__main__":
    unittest.main()
