"""Offline tests for llm/schemas.py (INTENT, JEV_STEP, REFLECT, OUTLINE, parse) and Writer/Jev schema wiring."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tests.harness._fixtures import BUGGY_REPO, write
from kgirl.harness.jev import CODE_OPS, CodeEnvironment, Jev, JevConfig, parse_decision
from kgirl.harness.mind.reflect import Reflection
from kgirl.harness.mind.writer import CRITIC_SYSTEM, DRAFT_SYSTEM, PLAN_SYSTEM, Writer


class SchemaModuleTests(unittest.TestCase):
    def test_exports_and_reflect_keys_match_reflection_parse(self):
        from kgirl.harness.llm import schemas

        for name in ("INTENT", "JEV_STEP", "REFLECT", "OUTLINE"):
            self.assertIsInstance(getattr(schemas, name), dict, name)
        self.assertFalse(hasattr(schemas, "BUILD_VOTE"), "Builder voting stays 100% deterministic")

        expected_reflect_keys = {
            "summary", "title", "threads", "commitments", "closed",
            "tags", "facts", "preferences", "lessons", "mistakes", "feedback",
        }
        self.assertEqual(set(schemas.REFLECT["properties"].keys()), expected_reflect_keys)

    def test_parse_validates_all_four_schemas_and_rejects_bad_input(self):
        from kgirl.harness.llm import schemas

        # INTENT
        self.assertEqual(schemas.parse('{"intent": "blast"}', schemas.INTENT), {"intent": "blast"})
        self.assertIsNone(schemas.parse('{"intent": "unknown_verb"}', schemas.INTENT))

        # JEV_STEP
        self.assertEqual(schemas.parse('{"op": "OPEN", "target": 2}', schemas.JEV_STEP), {"op": "OPEN", "target": 2})
        self.assertEqual(
            schemas.parse('<think>pick open</think>\n{"op": "SEARCH", "arg": "mean"}', schemas.JEV_STEP),
            {"op": "SEARCH", "arg": "mean"},
        )
        self.assertIsNone(schemas.parse('{"op": "OPEN", "target": true}', schemas.JEV_STEP))  # bool is not int
        self.assertIsNone(schemas.parse("OPEN 2", schemas.JEV_STEP))

        # REFLECT round-trips cleanly through Reflection.parse
        sample = {
            "summary": "Fixed parser bug.",
            "title": "Parser fix",
            "threads": ["Verify edge cases"],
            "commitments": [{"text": "Add unit tests", "who": "kgirl"}],
            "closed": ["C1"],
            "tags": ["parser"],
            "facts": ["Repo uses unittest"],
            "preferences": ["Keep answers short"],
            "lessons": ["Read traceback first"],
            "mistakes": ["Avoid bare except"],
            "feedback": {"A1": "positive"},
        }
        parsed = schemas.parse(json.dumps(sample), schemas.REFLECT)
        self.assertEqual(parsed, sample)
        ref = Reflection.parse(parsed)
        self.assertEqual(ref.summary, "Fixed parser bug.")
        self.assertEqual(ref.commitments, [("Add unit tests", "kgirl")])
        self.assertEqual(ref.verdicts, {"A1": "positive"})
        self.assertIsNone(schemas.parse('{"feedback": {"A1": "maybe"}}', schemas.REFLECT))

        # OUTLINE
        outline = {
            "title": "Short Guide",
            "audience": "devs",
            "thesis": "Tests catch traps early.",
            "sections": [{"heading": "Start", "points": ["one"], "words": 100}],
        }
        self.assertEqual(schemas.parse(f"```json\n{json.dumps(outline)}\n```", schemas.OUTLINE), outline)
        self.assertIsNone(schemas.parse('{"title": "Missing sections"}', schemas.OUTLINE))
        self.assertIsNone(schemas.parse("not json at all", schemas.OUTLINE))


class JevAndWriterSchemaWiringTests(unittest.TestCase):
    def test_parse_decision_accepts_json_step_and_falls_back_to_regex(self):
        d = parse_decision('{"op": "OPEN", "target": 1}', CODE_OPS, 4)
        self.assertEqual((d.op, d.target, d.arg), ("OPEN", 1, ""))
        self.assertEqual(d.raw, "OPEN 1")

        d2 = parse_decision('{"op": "SEARCH", "arg": "mean denominator"}', CODE_OPS, 4)
        self.assertEqual((d2.op, d2.target, d2.arg), ("SEARCH", None, "mean denominator"))
        self.assertEqual(d2.raw, "SEARCH :: mean denominator")

        d3 = parse_decision('{"op": "RUN", "target": null, "arg": ""}', CODE_OPS, 4)
        self.assertEqual((d3.op, d3.target), ("RUN", None))
        self.assertEqual(d3.raw, "RUN")

        # Regex fallback still works on plain text
        d4 = parse_decision("OPEN 2", CODE_OPS, 4)
        self.assertEqual((d4.op, d4.target), ("OPEN", 2))

    def test_jev_passes_jev_step_format_when_decider_accepts_it(self):
        from kgirl.harness.llm import schemas

        seen_formats: list[dict | None] = []
        with tempfile.TemporaryDirectory() as tmp:
            repo = write(Path(tmp) / "calc", BUGGY_REPO)
            env = CodeEnvironment(repo, "inspect calc.py")

            def decider(system: str, prompt: str, *, format: dict | None = None) -> str:
                seen_formats.append(format)
                return '{"op": "DONE", "arg": "checked"}'

            traj = Jev(env, decider, config=JevConfig(max_steps=3)).run("inspect calc.py")
            self.assertEqual(traj.outcome, "done")
            self.assertEqual(seen_formats, [schemas.JEV_STEP])

    def test_writer_requests_outline_schema_and_falls_back_to_first_json(self):
        from kgirl.harness.llm import schemas

        seen_formats: list[tuple[str, dict | None]] = []

        def llm(system: str, prompt: str, max_tokens: int, temperature: float, format: dict | None = None) -> str:
            seen_formats.append((system, format))
            if system == PLAN_SYSTEM:
                return json.dumps({
                    "title": "Structured",
                    "audience": "engineers",
                    "thesis": "Schemas cut parse failures.",
                    "sections": [{"heading": "Intro", "points": ["why"], "words": 100}],
                })
            if system == DRAFT_SYSTEM:
                return "Intro body text."
            if system == CRITIC_SYSTEM:
                return '{"issues": []}'
            return "Revised."

        draft = Writer(llm).write("Explain structured outputs.")
        self.assertEqual(draft.title, "Structured")
        self.assertEqual(seen_formats[0], (PLAN_SYSTEM, schemas.OUTLINE))
        self.assertIsNone(seen_formats[1][1])

        # Fallback: non-schema chatter wrapping valid JSON still parses via first_json
        def messy_llm(system: str, prompt: str, max_tokens: int, temperature: float, format: dict | None = None) -> str:
            if system == PLAN_SYSTEM:
                return 'Here is the plan:\n{"sections": [{"heading": "Only", "points": ["p"]}]}'
            return "Body."

        draft2 = Writer(messy_llm).write("Brief.", revise=False)
        self.assertEqual(draft2.title, "Untitled")
        self.assertEqual(draft2.sections, [("Only", "Body.")])


if __name__ == "__main__":
    unittest.main()
