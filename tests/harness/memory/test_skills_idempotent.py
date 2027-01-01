"""Lane E item 6: skills.forge is idempotent: a second forge refreshes the skill, it does not duplicate it."""

import json
import tempfile
import unittest
from pathlib import Path

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness.skills import forge
from kgirl.harness.soup import Soup

STEPS = [{"op": "SEARCH", "arg": "mean"}, {"op": "OPEN", "key": "calc.py"}, {"op": "EDIT", "key": "calc.py"},
         {"op": "RUN"}, {"op": "DONE"}]
OTHER = [{"op": "OPEN", "key": "io.py"}, {"op": "EDIT", "key": "io.py"}, {"op": "RUN"}, {"op": "DONE"}]


def traj(soup, text, steps=STEPS, goal="fix mean denominator", scope="calc", status="active"):
    return soup.add(text, kind="trajectory", scope=scope, status=status,
                    data=json.dumps({"goal": goal, "steps": steps, "files": ["calc.py"], "verify": ["pytest"]}))


class IdempotentForge(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.soup = Soup(Path(self.tmp.name) / "soup.db")
        traj(self.soup, "run one")
        traj(self.soup, "run two")

    def tearDown(self):
        self.soup.close()
        self.tmp.cleanup()

    def skills(self):
        return self.soup.all(kind="skill")

    def test_a_second_forge_makes_no_duplicate_and_does_not_inflate_support(self):
        first = forge(self.soup)
        self.assertEqual(len(first), 1)
        (frag,) = self.skills()
        self.assertEqual(frag.support, 2)
        for _ in range(3):
            again = forge(self.soup)
        self.assertEqual(len(again), 1)
        (frag,) = self.skills()
        self.assertEqual(frag.support, 2)                     # set to what the trajectories show, never added to
        self.assertEqual(again[0].fragment, frag.id)

    def test_new_evidence_updates_support_and_utility_in_place(self):
        forge(self.soup)
        (frag,) = self.skills()
        third = traj(self.soup, "run three", goal="fix the mean denominator in calc")
        self.soup.credit([third], False, 6)                   # a bad run drags the group's utility down
        forge(self.soup, min_utility=0.0)
        (after,) = self.skills()
        self.assertEqual(after.id, frag.id)
        self.assertEqual(after.support, 3)
        rec = json.loads(after.data)
        self.assertEqual(rec["support"], 3)
        self.assertLess(rec["utility"], 0.5 + 1e-9)
        self.assertLess(rec["utility"], json.loads(frag.data)["utility"])
        self.assertIn("fix the mean denominator in calc", rec["goals"])

    def test_status_is_left_alone_and_a_retired_skill_stays_retired(self):
        forge(self.soup)
        (frag,) = self.skills()
        self.soup.set_status(frag.id, "active", "promoted by user")
        forge(self.soup)
        self.assertEqual(self.soup.get(frag.id).status, "active")
        self.soup.set_status(frag.id, "retired", "user dropped it")
        forge(self.soup)
        self.assertEqual([(f.id, f.status) for f in self.skills()], [(frag.id, "retired")])

    def test_a_different_routine_is_a_different_skill(self):
        forge(self.soup)
        traj(self.soup, "io one", steps=OTHER, goal="fix csv parsing")
        traj(self.soup, "io two", steps=OTHER, goal="fix csv header parsing")
        forge(self.soup)
        forge(self.soup)
        self.assertEqual(len(self.skills()), 2)

    def test_skills_stored_before_group_keys_existed_are_matched_by_name(self):
        legacy = self.soup.add("skill old: x", kind="skill", source="forge", scope="calc", status="staged",
                               data=json.dumps({"name": "calc-mean-denominator"}))
        sk = forge(self.soup, store=False)[0]
        self.soup.db.execute("UPDATE fragments SET data=? WHERE id=?",
                             (json.dumps({"name": sk.name}), legacy))
        forge(self.soup)
        self.assertEqual(len(self.skills()), 1)
        self.assertEqual(json.loads(self.skills()[0].data)["group"], sk.group)

    def test_store_false_writes_nothing(self):
        forge(self.soup, store=False)
        self.assertEqual(self.skills(), [])


if __name__ == "__main__":
    unittest.main()
