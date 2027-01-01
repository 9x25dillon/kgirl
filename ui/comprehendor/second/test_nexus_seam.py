"""Tests for standalone read-only second/nexus_seam.py (#3809)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nexus_seam


class NexusSeamTests(unittest.TestCase):
    def test_empty_and_mutating_queries_never_spawn_subprocess(self):
        with mock.patch("subprocess.run") as run_mock:
            for text in (
                "",
                "   ",
                "delete that branch",
                "run self-learning",
                "commit and push",
            ):
                out = nexus_seam.ask(text)
                self.assertEqual(set(out.keys()), {"answer", "evidence", "confidence"})
                self.assertIsInstance(out["answer"], str)
                self.assertEqual(out["evidence"], [])
                self.assertEqual(out["confidence"], 0.0)
            run_mock.assert_not_called()

    def test_never_raises_on_missing_copy_or_subprocess_error(self):
        with mock.patch.dict(os.environ, {"SECOND_KGIRL_CODE": "/nonexistent/kgirl"}):
            out = nexus_seam.ask("status")
            self.assertEqual(out["confidence"], 0.0)
            self.assertIn("can't find", out["answer"])

        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            home.mkdir()
            (home / "atlas.db").write_bytes(b"")
            (home / "soup.db").write_bytes(b"")
            with mock.patch.dict(
                os.environ,
                {
                    "SECOND_KGIRL_CODE": "/home/kill/work/kgirl-live",
                    "SECOND_KGIRL_HOME": str(home),
                },
            ):
                with mock.patch(
                    "subprocess.run", side_effect=subprocess.TimeoutExpired("py", 12)
                ):
                    out = nexus_seam.ask("status")
                    self.assertEqual(out["confidence"], 0.0)
                    self.assertEqual(out["evidence"], [])

    def test_uninitialized_home_creates_no_files(self):
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty"
            empty.mkdir()
            with mock.patch.dict(os.environ, {"SECOND_KGIRL_HOME": str(empty)}):
                out = nexus_seam.ask("how is kgirl doing?")
            self.assertEqual(out["confidence"], 0.0)
            self.assertEqual(list(empty.iterdir()), [])

    def test_end_to_end_against_initialized_scratch_kgirl_live_home(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "init"
            home.mkdir()
            subprocess.run(
                [
                    "/home/kill/.kgirl/venv/bin/python3",
                    "-B",
                    "-c",
                    'import sys; sys.path.insert(0, "/home/kill/work/kgirl-live/src"); '
                    "from kgirl.harness.assistant import Assistant; a = Assistant(sys.argv[1]); a.close()",
                    str(home),
                ],
                check=True,
            )
            with mock.patch.dict(
                os.environ,
                {
                    "SECOND_KGIRL_CODE": "/home/kill/work/kgirl-live",
                    "SECOND_KGIRL_HOME": str(home),
                },
            ):
                st = nexus_seam.ask("how is kgirl doing?")
                tr = nexus_seam.ask("nexus trajectories please")
                ex = nexus_seam.ask("why did coherence drop?")
            self.assertEqual(st["confidence"], 1.0)
            self.assertEqual(len(st["evidence"]), 2)
            self.assertIn("indexed repos", st["answer"])
            self.assertEqual(tr["confidence"], 1.0)
            self.assertIn("active trajectories", tr["answer"])
            self.assertIsInstance(ex["confidence"], float)
            self.assertTrue(0.0 <= ex["confidence"] <= 1.0)
            self.assertIsInstance(ex["evidence"], list)
            self.assertIn("Nexus Intuitive Reasoning", ex["answer"])

    def test_ways_direct_routes_general_kgirl_questions_to_nexus_seam(self):
        import ways

        with tempfile.TemporaryDirectory() as td:
            w = ways.Ways(td)
            fake = {
                "answer": "Nexus sees 4 repos.",
                "evidence": ["/tmp/atlas.db"],
                "confidence": 1.0,
            }
            with mock.patch.object(nexus_seam, "ask", return_value=fake) as ask_mock:
                out = w.direct("how is kgirl doing?", "part")
                ask_mock.assert_called_once_with("how is kgirl doing?")
            self.assertIn("Nexus sees 4 repos.", out)
            self.assertIn("/tmp/atlas.db", out)

            with mock.patch.object(nexus_seam, "ask") as ask_mock:
                part_out = w.direct("what is the atlas in kgirl", "part")
                ask_mock.assert_not_called()
            self.assertTrue(part_out)


if __name__ == "__main__":
    unittest.main()
