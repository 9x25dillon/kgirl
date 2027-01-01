"""Historical routine context stays scoped, bounded, and separate from credit."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests.harness._fixtures  # noqa: F401 (source path)
from tests.harness.mind.test_mind import MindCase
from kgirl.harness.mind import mind as mind_module
from kgirl.harness.mind.budget import Block, fit, refit, render_report
from kgirl.harness.mind.intuition import routine_context
from kgirl.harness.soup import Soup
from kgirl.harness.util import estimate_tokens


GOAL = "repair the mean calculation"


def add_routine(soup, label, *, scope="calc", status="active", goal=GOAL, steps=None):
    return soup.add(
        label, kind="trajectory", scope=scope, status=status,
        data=json.dumps({"goal": goal, "steps": steps if steps is not None else [
            {"op": "OPEN", "key": "calc.py"}, {"op": "EDIT", "key": "calc.py def mean(xs)"},
        ]}),
    )


class RoutineContextTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.soup = Soup(Path(self.tmp.name) / "soup.db")
        self.addCleanup(self.soup.close)

    def test_scope_and_review_status_are_required(self):
        global_id = add_routine(self.soup, "global", scope="*")
        scoped_id = add_routine(self.soup, "local")
        add_routine(self.soup, "another repo", scope="other")
        add_routine(self.soup, "not reviewed", status="staged")
        add_routine(self.soup, "retired", status="retired")
        self.assertEqual({fid for fid, _ in routine_context(self.soup, GOAL, "calc")},
                         {global_id, scoped_id})
        self.assertEqual([fid for fid, _ in routine_context(self.soup, GOAL, None)], [global_id])

    def test_malformed_records_do_not_break_prompt_construction(self):
        invalid = [None, [], "text", {"goal": GOAL, "steps": None},
                   {"goal": 7, "steps": [{"op": "OPEN"}]},
                   {"goal": GOAL, "steps": [7]},
                   {"goal": GOAL, "steps": [{"op": " "}]},
                   {"goal": GOAL, "steps": [{"op": "OPEN", "key": []}]}]
        for i, record in enumerate(invalid):
            self.soup.add(f"bad record {i}", kind="trajectory", scope="calc", data=json.dumps(record))
        self.soup.add("broken JSON", kind="trajectory", scope="calc", data="{")
        valid = add_routine(self.soup, "valid")
        self.assertEqual([fid for fid, _ in routine_context(self.soup, GOAL, "calc")], [valid])

    def test_learned_utility_orders_equally_relevant_candidates_without_writes(self):
        bad = add_routine(self.soup, "unhelpful")
        good = add_routine(self.soup, "helpful")
        self.soup.credit([bad], success=False, weight=3)
        self.soup.credit([good], success=True, weight=3)
        ledger = len(self.soup.ledger(limit=1000))
        rows = routine_context(self.soup, GOAL, "calc")
        self.assertEqual([fid for fid, _ in rows], [good, bad])
        self.assertEqual(len(self.soup.ledger(limit=1000)), ledger)
        self.assertGreater(json.loads(rows[0][1])["utility"], json.loads(rows[1][1])["utility"])

    def test_records_are_complete_and_fit_the_budget(self):
        for i in range(5):
            add_routine(self.soup, f"routine {i}")
        rows = routine_context(self.soup, GOAL, "calc", budget_tokens=180, limit=50)
        self.assertTrue(rows)
        self.assertLessEqual(len(rows), 3)
        self.assertLessEqual(estimate_tokens("\n".join(line for _, line in rows)), 180)
        for fid, line in rows:
            self.assertEqual(json.loads(line)["fragment_id"], fid)
            self.assertEqual(len(line.splitlines()), 1)
        self.assertEqual(routine_context(self.soup, GOAL, "calc", budget_tokens=1), [])

    def test_long_routine_reports_omitted_steps_and_keeps_one_line(self):
        steps = [{"op": "SEARCH", "arg": 'mean\n"quoted"\u2028detail'} for _ in range(6)]
        add_routine(self.soup, "long routine", steps=steps)
        rows = routine_context(self.soup, GOAL, "calc", budget_tokens=400)
        record = json.loads(rows[0][1])
        self.assertEqual(len(record["steps"]), 3)
        self.assertEqual(record["remaining_steps"], 3)
        self.assertEqual(len(rows[0][1].splitlines()), 1)

    def test_unrelated_or_empty_requests_have_no_guidance(self):
        add_routine(self.soup, "unrelated")
        for query in ("", "  ", "paint a lunar landscape"):
            self.assertEqual(routine_context(self.soup, query, "calc"), [])
        self.assertEqual(routine_context(self.soup, GOAL, "calc", limit=0), [])

    def test_budget_and_refit_drop_whole_records_before_rules(self):
        fid = add_routine(self.soup, "routine")
        line = routine_context(self.soup, GOAL, "calc")[0][1]
        blocks = [Block("rules", ["keep the user's rules"], fixed=True),
                  Block("intuition", [line], "PAST ROUTINES:", priority=20, clip=False)]
        initial = fit(blocks, 1000)
        self.assertIn(str(fid), initial.text("intuition"))
        tight = fit(blocks, blocks[0].tokens() + 10)
        self.assertEqual(tight.kept["intuition"], [])
        self.assertEqual(tight.kept["rules"], blocks[0].items)
        self.assertFalse(tight.cut["intuition"]["clipped"])
        resized, _ = refit(initial, ["tool output " * 50], blocks[0].tokens() + 150)
        self.assertEqual(resized.kept["intuition"], [])
        self.assertEqual(resized.kept["rules"], blocks[0].items)
        self.assertIn("PAST ROUTINES", render_report(tight.meta()))


class MindRoutineGuidanceTests(MindCase):
    def test_chat_records_candidates_without_automatic_feedback_credit(self):
        mind = self.mind("I will inspect the current mean implementation.", context_tokens=8192)
        fid = add_routine(self.a.soup, "prior calculation repair")
        conv = mind.start(scope="calc")
        reply = mind.chat(conv, GOAL)
        answer = mind.store.turns(conv)[-1]
        self.assertIn("PAST ROUTINES", self.chat.calls[0][0])
        self.assertEqual(answer.meta["intuition"], {"considered": [fid], "advisory": True})
        self.assertNotIn(fid, reply.recalled)
        self.assertEqual(reply.tools, [])
        mind.feedback(conv, "positive")
        fragment = self.a.soup.get(fid)
        self.assertEqual((fragment.wins, fragment.losses), (0.0, 0.0))
        self.assertIn("PAST ROUTINES", mind.context_report(conv))

    def test_cut_candidates_are_absent_from_prompt_and_metadata(self):
        mind = self.mind(context_tokens=8192)
        fid = add_routine(self.a.soup, "prior repair")
        conv = mind.start(scope="calc")

        def fixed_only(blocks, budget):
            return fit(blocks, sum(block.tokens() for block in blocks if block.fixed))

        with mock.patch.object(mind_module, "fit", side_effect=fixed_only):
            prompt = mind._prompt(conv, GOAL)
        self.assertNotIn("PAST ROUTINES", prompt.system)
        self.assertNotIn("intuition", prompt.meta)
        self.assertNotIn(fid, prompt.recalled)
        self.assertGreater(prompt.meta["budget"]["dropped"]["intuition"]["items"], 0)

    def test_global_chat_does_not_recall_another_repositories_routine(self):
        mind = self.mind(context_tokens=8192)
        add_routine(self.a.soup, "repository-specific")
        conv = mind.start()
        prompt = mind._prompt(conv, GOAL)
        self.assertNotIn("PAST ROUTINES", prompt.system)
        self.assertNotIn("intuition", prompt.meta)


if __name__ == "__main__":
    unittest.main()
