"""Regression cases for routine disagreement and step-specific outcome feedback.

Uses isolated Soup databases and a scripted environment; no models or GPU needed.
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import tests.harness._fixtures  # noqa: F401 (source path)
from kgirl.harness.jev.agent import Jev, JevConfig, Trajectory
from kgirl.harness.jev.env import ActionResult, Element, Observation
from kgirl.harness.jev.intuition import Intuition, Proposal, Routine, RoutineCandidate, RoutineStep
from kgirl.harness.jev.ops import OpSpec
from kgirl.harness.jev.swarm import Swarm, SwarmResult
from kgirl.harness.nexus import Nexus
from kgirl.harness.soup import Soup
from kgirl.harness.soup.curator import Curator


GOAL = "repair the mean calculation"


class ScriptedEnvironment:
    ops = {
        "OPEN": OpSpec("OPEN", needs_target=True),
        "EDIT": OpSpec("EDIT", needs_target=True),
        "DONE": OpSpec("DONE", needs_arg=True, terminal=True),
    }

    def observe(self):
        return Observation("ready", (Element("file", "calc.py"), Element("file", "other.py")))

    def act(self, decision):
        if decision.op == "EDIT":
            return ActionResult(False, "edit could not be applied")
        if decision.op == "DONE":
            return ActionResult(True, "recovered", terminal=True, success_claimed=True)
        return ActionResult(True, "opened")


class IntuitionDecisionTests(unittest.TestCase):
    def routine(self, key="calc.py", fragment_id=1):
        return Routine(GOAL, [RoutineStep("OPEN", key)], support=3, fragment_id=fragment_id)

    def test_conflicting_memories_defer_to_model_in_either_order(self):
        routines = [self.routine(), self.routine("other.py", 2)]
        for order in (routines, list(reversed(routines))):
            with self.subTest(order=[r.fragment_id for r in order]):
                decide = Mock(return_value="DONE :: considered both alternatives")
                intuition = Intuition(order)
                proposal = intuition.propose(GOAL, [], ScriptedEnvironment().observe().elements, {"OPEN"})
                self.assertLess(proposal.confidence, intuition.threshold)
                trajectory = Jev(ScriptedEnvironment(), decide, intuition=intuition).run(GOAL)
                self.assertEqual(trajectory.intuition_steps, 0)
                self.assertEqual(trajectory.llm_calls, 1)
                self.assertEqual(trajectory.outcome, "done")

    def test_uncontested_routine_still_replays(self):
        decide = Mock(return_value="DONE :: finished")
        trajectory = Jev(ScriptedEnvironment(), decide, intuition=Intuition([self.routine()])).run(GOAL)
        self.assertEqual(trajectory.intuition_steps, 1)
        self.assertEqual(trajectory.routines_used, [1])

    def test_ambiguous_target_is_not_replayed(self):
        table = [Element("file", "calc.py (2 lines)"), Element("file", "calc.py (9 lines)")]
        self.assertIsNone(Intuition([self.routine()]).propose(GOAL, [], table, {"OPEN"}))

    def test_failure_is_attributed_only_to_routines_proposing_that_step(self):
        short = self.routine(fragment_id=11)
        long = Routine(GOAL, [RoutineStep("OPEN", "calc.py"), RoutineStep("EDIT", "calc.py")],
                       support=3, fragment_id=22)
        trajectory = Jev(ScriptedEnvironment(), Mock(return_value="DONE :: recovered"),
                         intuition=Intuition([short, long])).run(GOAL)
        self.assertEqual(trajectory.outcome, "done")
        self.assertTrue(trajectory.surprised)
        self.assertEqual(set(trajectory.routines_used), {11, 22})
        self.assertEqual(trajectory.routines_failed, [22])
        self.assertEqual(trajectory.llm_calls, 1)

    def test_invalid_replay_keeps_its_source_and_receives_failure_attribution(self):
        bad = Routine(GOAL, [RoutineStep("BOGUS")], support=3, fragment_id=22)
        trajectory = Jev(ScriptedEnvironment(), Mock(return_value="DONE :: recovered"),
                         config=JevConfig(max_steps=3), intuition=Intuition([bad])).run(GOAL)
        self.assertEqual(trajectory.steps[0].source, "intuition")
        self.assertEqual(trajectory.steps[0].op, "INVALID")
        self.assertEqual(trajectory.routines_failed, [22])
        self.assertEqual(trajectory.outcome, "done")

    def test_ephemeral_routine_never_enters_persistent_credit_ids(self):
        trajectory = Jev(ScriptedEnvironment(), Mock(return_value="DONE :: finished"),
                         intuition=Intuition([self.routine(fragment_id=None)])).run(GOAL)
        self.assertEqual(trajectory.intuition_steps, 1)
        self.assertEqual(trajectory.routines_used, [])
        self.assertEqual(trajectory.routines_failed, [])


    def test_uncertain_options_reach_model_without_becoming_replay_credit(self):
        decide = Mock(side_effect=["OPEN 1", "DONE :: chose after inspecting"])
        routines = [self.routine(), self.routine("other.py", 2)]
        trajectory = Jev(ScriptedEnvironment(), decide, intuition=Intuition(routines)).run(GOAL)
        prompt = decide.call_args_list[0].args[1]
        self.assertIn("UNCERTAIN ROUTINE OPTIONS", prompt)
        self.assertIn('"action": "OPEN 0"', prompt)
        self.assertIn('"action": "OPEN 1"', prompt)
        self.assertEqual(trajectory.llm_calls, 2)
        self.assertEqual(trajectory.routines_used, [])
        self.assertEqual(trajectory.routines_failed, [])
        self.assertEqual(trajectory.intuition_trace()["replayed"], [])
        self.assertEqual(trajectory.intuition_considered[0]["step"], 1)
        self.assertEqual({row["fragment_ids"][0] for row in
                          trajectory.intuition_considered[0]["options"]}, {1, 2})
        self.assertEqual(trajectory.steps[0].source, "llm")
        self.assertEqual(trajectory.steps[0].routine_ids, ())
        self.assertIsNone(trajectory.steps[0].intuition_confidence)

    def test_unrelated_goal_does_not_add_historical_options(self):
        decide = Mock(return_value="DONE :: unrelated task")
        trajectory = Jev(ScriptedEnvironment(), decide,
                         intuition=Intuition([self.routine()])).run("paint the lunar landscape")
        self.assertNotIn("UNCERTAIN ROUTINE OPTIONS", decide.call_args.args[1])
        self.assertEqual(trajectory.intuition_considered, [])

    def test_replay_trace_preserves_each_action_source_and_failure(self):
        short = self.routine(fragment_id=11)
        long = Routine(GOAL, [RoutineStep("OPEN", "calc.py"), RoutineStep("EDIT", "calc.py")],
                       support=3, fragment_id=22)
        decide = Mock(return_value="DONE :: recovered")
        trajectory = Jev(ScriptedEnvironment(), decide,
                         intuition=Intuition([short, long])).run(GOAL)
        trace = json.loads(json.dumps(trajectory.intuition_trace()))
        self.assertEqual(trace["considered"], [])
        self.assertEqual([row["fragment_ids"] for row in trace["replayed"]], [[11, 22], [22]])
        self.assertEqual([row["ok"] for row in trace["replayed"]], [True, False])
        self.assertTrue(all(row["confidence"] >= 0.6 for row in trace["replayed"]))
        self.assertNotIn("UNCERTAIN ROUTINE OPTIONS", decide.call_args.args[1])
        self.assertEqual(trajectory.steps[-1].routine_ids, ())

    def test_invalid_replay_is_visible_in_trace(self):
        bad = Routine(GOAL, [RoutineStep("BOGUS")], support=3, fragment_id=22)
        trajectory = Jev(ScriptedEnvironment(), Mock(return_value="DONE :: recovered"),
                         intuition=Intuition([bad])).run(GOAL)
        replayed = trajectory.intuition_trace()["replayed"]
        self.assertEqual(len(replayed), 1)
        self.assertEqual(replayed[0]["fragment_ids"], [22])
        self.assertFalse(replayed[0]["ok"])
        self.assertEqual(replayed[0]["action"], "BOGUS")

    def test_advice_is_capped_and_legacy_proposal_still_works(self):
        sources = tuple(range(-2, 20))
        candidate = RoutineCandidate("SEARCH :: mean\n" + "x" * 500, 0.3, sources)
        rows = Proposal("SEARCH", 0.3, sources, (candidate,) * 5).advice()
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["fragment_ids"], list(range(1, 9)))
        self.assertEqual(rows[0]["additional_sources"], 11)
        self.assertLessEqual(len(rows[0]["action"]), 200)
        self.assertEqual(len(rows[0]["action"].splitlines()), 1)
        self.assertEqual(Proposal("OPEN 0", 0.4, (9,)).advice()[0]["fragment_ids"], [9])


class IntuitionLearningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.soup = Soup(self.root / "soup.db")
        self.addCleanup(self.soup.close)
        self.helpful = self.add_routine("calc.py")
        self.failed = self.add_routine("other.py")
        self.llm = Mock(side_effect=AssertionError("learning must not call a model in this fixture"))
        # gamma 1.0: assert credit attribution alone, without the curator's forgetting decay
        self.swarm = Swarm(self.llm, self.soup, curator=Curator(self.soup, gamma_fn=lambda g: 1.0))

    def add_routine(self, key):
        return self.soup.add(
            f"routine opening {key}", kind="trajectory", status="active", scope="calc",
            data=json.dumps({"goal": GOAL, "steps": [{"op": "OPEN", "key": key}]}),
        )

    def learn(self, winner, trajectories):
        result = SwarmResult(GOAL, winner, trajectories, None)
        with patch.object(self.swarm, "_distill", return_value=[]):
            self.swarm._learn(result, "calc", None)
        self.llm.assert_not_called()
        return result

    def test_recovery_does_not_reward_failed_routine_or_double_credit_recall(self):
        winner = Trajectory("winner", GOAL, outcome="done", verified=True, surprised=True,
                            recalled=[self.helpful, self.failed],
                            routines_used=[self.helpful, self.failed, self.failed],
                            routines_failed=[self.failed, self.failed])
        result = self.learn(winner, [winner])
        good, bad = self.soup.get(self.helpful), self.soup.get(self.failed)
        self.assertEqual((good.wins, good.losses), (1.0, 0.0))
        self.assertEqual((bad.wins, bad.losses), (0.0, 0.5))
        staged = self.soup.get(result.proposals[0][0])
        self.assertEqual(staged.status, "staged")
        self.assertEqual(json.loads(staged.data)["routines_failed"], [self.failed])

    def test_no_winner_still_teaches_from_explicit_failure_once(self):
        trajectory = Trajectory("failed", GOAL, outcome="exhausted", surprised=True,
                                recalled=[self.failed], routines_used=[self.helpful, self.failed],
                                routines_failed=[self.failed])
        before = Intuition.from_soup(self.soup, scope="calc")
        table = ScriptedEnvironment().observe().elements
        before_score = before.propose(GOAL, [], table, {"OPEN"}).confidence
        self.learn(None, [trajectory, trajectory])
        self.assertEqual(self.soup.get(self.failed).losses, 0.5)
        self.assertEqual(self.soup.get(self.helpful).losses, 0.0)
        learned = Intuition.from_soup(self.soup, scope="calc").propose(GOAL, [], table, {"OPEN"})
        self.assertEqual(learned.line, "OPEN 0")
        self.assertGreater(learned.confidence, before_score)
        self.assertEqual(self.soup.all(status="staged", kind="trajectory"), [])

    def test_cancellation_alone_is_not_negative_evidence(self):
        trajectory = Trajectory("cancelled", GOAL, outcome="cancelled",
                                recalled=[self.helpful], routines_used=[self.helpful])
        self.learn(None, [trajectory])
        fragment = self.soup.get(self.helpful)
        self.assertEqual((fragment.wins, fragment.losses), (0.0, 0.0))

    def test_failure_in_another_agent_prevents_reward_in_same_swarm(self):
        winner = Trajectory("winner", GOAL, outcome="done", verified=True,
                            routines_used=[self.failed], recalled=[self.failed])
        loser = Trajectory("loser", GOAL, outcome="exhausted", surprised=True,
                           routines_used=[self.failed], routines_failed=[self.failed])
        self.learn(winner, [winner, loser])
        fragment = self.soup.get(self.failed)
        self.assertEqual((fragment.wins, fragment.losses), (0.0, 0.5))

    def test_nexus_and_jev_both_defer_when_routines_conflict(self):
        assistant = SimpleNamespace(home=self.root, soup=self.soup, atlas=Mock())
        assistant.atlas.search.return_value = []
        with patch("kgirl.harness.nexus.blast_radius", return_value=SimpleNamespace(impacts=[], by_repo={})):
            plan = Nexus(assistant).reason(GOAL, repo="calc")
        proposal = Intuition.from_soup(self.soup, scope="calc").propose(
            GOAL, [], ScriptedEnvironment().observe().elements, {"OPEN"},
        )
        self.assertEqual(plan.mode, "system1_assisted")
        self.assertAlmostEqual(plan.confidence, proposal.confidence)
        self.assertTrue(any("disagree" in note for note in plan.notes))


    def test_considered_candidates_are_staged_as_evidence_without_credit(self):
        routines = [Routine(GOAL, [RoutineStep("OPEN", "calc.py")], fragment_id=self.helpful),
                    Routine(GOAL, [RoutineStep("OPEN", "other.py")], fragment_id=self.failed)]
        winner = Jev(ScriptedEnvironment(), Mock(return_value="DONE :: considered options"),
                     intuition=Intuition(routines)).run(GOAL)
        winner.verified = True
        result = self.learn(winner, [winner])
        record = json.loads(self.soup.get(result.proposals[0][0]).data)
        self.assertTrue(record["intuition_trace"]["considered"])
        self.assertEqual(record["intuition_trace"]["replayed"], [])
        for fid in (self.helpful, self.failed):
            fragment = self.soup.get(fid)
            self.assertEqual((fragment.wins, fragment.losses), (0.0, 0.0))
        self.assertIn("considered in 1 decision(s)", result.render())

    def test_step_event_reports_executed_source_and_confidence(self):
        routine = Routine(GOAL, [RoutineStep("OPEN", "calc.py")], fragment_id=self.helpful)
        trajectory = Jev(ScriptedEnvironment(), Mock(return_value="DONE :: finished"),
                         intuition=Intuition([routine])).run(GOAL)
        events = []
        self.swarm.emit = lambda topic, payload: events.append((topic, payload))
        self.swarm._on_step(trajectory.jev_id, trajectory.steps[0])
        topic, payload = events[0]
        self.assertEqual(topic, "jev.step")
        self.assertEqual(payload["source"], "intuition")
        self.assertEqual(payload["routine_ids"], [self.helpful])
        self.assertGreaterEqual(payload["intuition_confidence"], 0.6)
        self.assertTrue(payload["ok"])


if __name__ == "__main__":
    unittest.main()
