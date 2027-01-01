"""Lane E item 3: H0 consolidation proposals in mind/reflect.py, and structured (format=) reflection with fallback."""

import json
import tempfile
import unittest
from pathlib import Path

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness.mind import reflect as R
from kgirl.harness.mind.conversations import ConversationStore
from kgirl.harness.mind.reflect import (Reflector, apply_merge, merge_clusters, pending_merges, propose_merges,
                                        reject_merge)
from kgirl.harness.soup import CurationPolicy, Curator, Soup
from tests.harness.soup.fakes import FakeEmbedder

DUPS = ["the staging server is reachable at host ten dot zero dot zero dot seven",
        "the staging server is reachable at host ten dot zero dot zero dot seven today",
        "staging server is reachable at host ten dot zero dot zero dot seven"]
OTHER = "the build always runs the full pytest suite before every merge into main"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        home = Path(self.tmp.name)
        self.soup = Soup(home / "soup.db")
        self.curator = Curator(self.soup)
        self.store = ConversationStore(home / "conversations.db")

    def tearDown(self):
        self.store.close()
        self.soup.close()
        self.tmp.cleanup()


class ConsolidationTests(Base):
    def seed(self):
        dups = [self.soup.add(t, kind="fact") for t in DUPS]
        other = self.soup.add(OTHER, kind="fact")
        return dups, other

    def test_h0_clusters_group_near_duplicates_only(self):
        dups, other = self.seed()
        clusters = merge_clusters(self.soup)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(sorted(f.id for f in clusters[0]), sorted(dups))
        self.assertNotIn(other, [f.id for f in clusters[0]])

    def test_a_merge_is_only_proposed_never_applied(self):
        dups, other = self.seed()
        made = propose_merges(self.soup)
        self.assertEqual(len(made), 1)
        self.assertEqual(self.soup.get(made[0]).status, "staged")
        self.assertTrue(all(self.soup.get(i).status == "active" for i in dups + [other]))
        self.assertEqual(propose_merges(self.soup), [])                      # not proposed twice
        (pid, keep, rest), = pending_merges(self.soup)
        self.assertEqual((pid, sorted([keep, *rest])), (made[0], sorted(dups)))

    def test_proposals_are_never_recalled_or_auto_promoted(self):
        self.seed()
        made = propose_merges(self.soup)
        self.soup.reinforce(made[0])
        self.soup.credit(made, True, 9)
        rep = Curator(self.soup, CurationPolicy(min_support=2, promote_lcb=0.4)).step()
        self.assertNotIn(made[0], rep.promoted)
        self.assertFalse(self.soup.recall("proposal keep retire near-duplicates", fallback=False).ids)

    def test_apply_retires_the_duplicates_and_keeps_the_strongest(self):
        dups, _ = self.seed()
        self.soup.credit([dups[1]], True, 3)
        self.soup.reinforce(dups[1])
        (pid,) = propose_merges(self.soup)
        retired = apply_merge(self.soup, pid)
        self.assertEqual(sorted(retired + [dups[1]]), sorted(dups))
        self.assertEqual(self.soup.get(dups[1]).status, "active")
        self.assertEqual(self.soup.get(dups[1]).support, 2 + len(retired))
        self.assertEqual(self.soup.get(pid).status, "retired")
        self.assertEqual(apply_merge(self.soup, pid), [])                    # nothing happens twice

    def test_reject_keeps_everything_and_does_not_come_back(self):
        dups, _ = self.seed()
        (pid,) = propose_merges(self.soup)
        self.assertTrue(reject_merge(self.soup, pid))
        self.assertTrue(all(self.soup.get(i).status == "active" for i in dups))
        self.assertEqual(propose_merges(self.soup), [])

    def test_clusters_stay_inside_kind_and_scope(self):
        self.soup.add(DUPS[0], kind="fact", scope="a")
        self.soup.add(DUPS[1], kind="fact", scope="b")
        self.soup.add(DUPS[2], kind="preference", scope="a")
        self.assertEqual(merge_clusters(self.soup), [])

    def test_vector_distance_is_used_when_every_member_has_one(self):
        a = self.soup.add("the automobile needs a new gearbox soon", kind="fact")
        b = self.soup.add("the vehicle needs a new gearbox soon", kind="fact")
        self.assertEqual(merge_clusters(self.soup), [])                      # words differ: no keyword cluster
        self.soup.backfill_vectors(FakeEmbedder())
        (cluster,) = merge_clusters(self.soup)
        self.assertEqual(sorted(f.id for f in cluster), sorted([a, b]))

    def test_reflection_stages_merges(self):
        for t in DUPS:
            self.soup.add(t, kind="fact")
        conv = self.store.new()
        for i in range(3):
            self.store.append(conv, "user", f"question {i}")
            self.store.append(conv, "assistant", f"answer {i}")
        llm = lambda system, prompt, mt, temp: json.dumps({"summary": "talked about staging"})  # noqa: E731
        ref = Reflector(llm, self.store, self.soup, self.curator).reflect(conv, force=True)
        self.assertEqual(len(ref.merges), 1)
        self.assertTrue(all(f.status == "active" for f in self.soup.all(kind="fact")))
        ref2 = Reflector(llm, self.store, self.soup, self.curator, consolidate=False).reflect(conv, force=True)
        self.assertIsNone(ref2)   # nothing new to reflect on


class StructuredReflectionTests(Base):
    def run_reflect(self, llm):
        conv = self.store.new()
        for i in range(3):
            self.store.append(conv, "user", f"question {i}")
            self.store.append(conv, "assistant", f"answer {i}")
        return Reflector(llm, self.store, self.soup, self.curator, consolidate=False).reflect(conv, force=True)

    def test_format_is_passed_when_the_callable_takes_it_and_the_schema_parser_wins(self):
        seen = {}

        def llm(system, prompt, mt, temp, format=None):
            seen["format"] = format
            return "SCHEMA-REPLY"

        old = R.REFLECT, R.parse_schema
        R.REFLECT = {"type": "object", "title": "reflect"}
        R.parse_schema = lambda text, schema: {"summary": "from the schema parser"} if text == "SCHEMA-REPLY" else None
        try:
            ref = Reflector(llm, self.store, self.soup, self.curator)
            self.assertTrue(ref._llm_format)
            out = self.run_reflect(llm)
        finally:
            R.REFLECT, R.parse_schema = old
        self.assertEqual(seen["format"], {"type": "object", "title": "reflect"})
        self.assertEqual(out.summary, "from the schema parser")

    def test_first_json_is_the_fallback_when_the_schema_parser_gives_up(self):
        old = R.REFLECT, R.parse_schema
        R.REFLECT, R.parse_schema = {"type": "object"}, lambda text, schema: None
        try:
            out = self.run_reflect(lambda s, p, mt, t, format=None: 'sure:\n```json\n{"summary": "fenced"}\n```')
        finally:
            R.REFLECT, R.parse_schema = old
        self.assertEqual(out.summary, "fenced")

    def test_a_plain_callable_gets_no_format_keyword(self):
        calls = []

        def llm(system, prompt, mt, temp):
            calls.append(1)
            return json.dumps({"summary": "plain"})

        old = R.REFLECT
        R.REFLECT = {"type": "object"}
        try:
            out = self.run_reflect(llm)
        finally:
            R.REFLECT = old
        self.assertEqual((out.summary, calls), ("plain", [1]))

    def test_without_lane_c_schemas_nothing_changes(self):
        out = self.run_reflect(lambda s, p, mt, t: json.dumps({"summary": "legacy"}))
        self.assertEqual(out.summary, "legacy")


if __name__ == "__main__":
    unittest.main()
