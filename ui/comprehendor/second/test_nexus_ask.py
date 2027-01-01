"""Offline tests for the second's single read-only Nexus seam."""

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nexus_seam


class NexusContractTests(unittest.TestCase):
    def test_classify_only_triggers_for_explicit_nexus_or_kgirl_questions(self):
        self.assertIsNone(nexus_seam.classify_question("what is the weather today"))
        self.assertEqual(
            nexus_seam.classify_question("how is kgirl doing?")[0], "status"
        )
        self.assertEqual(
            nexus_seam.classify_question("nexus trajectories please")[0],
            "trajectories",
        )
        self.assertEqual(
            nexus_seam.classify_question("ask nexus why coherence dropped")[0],
            "explain",
        )

    def test_mutating_requests_are_refused_before_any_subprocess(self):
        for phrase in (
            "ask kgirl to delete that branch",
            "nexus run self-learning now",
            "tell kgirl to commit and push",
            "kgirl restart the daemon",
        ):
            with mock.patch("subprocess.run") as run_mock:
                reply = nexus_seam.ask(phrase)
                run_mock.assert_not_called()
            self.assertIn("can't run or change anything", reply["answer"])

    def test_disallowed_read_modes_are_refused_without_running(self):
        for phrase in ("nexus checkpoint", "nexus open_app", "nexus git"):
            with mock.patch("subprocess.run") as run_mock:
                reply = nexus_seam.ask(phrase)
                run_mock.assert_not_called()
            self.assertIn("can't run or change anything", reply["answer"])

    def test_ask_passes_local_only_and_never_uses_shell(self):
        with tempfile.TemporaryDirectory() as td:
            code = Path(td) / "kgirl"
            (code / "src").mkdir(parents=True)
            py = Path(td) / "python3"
            py.write_text("", encoding="utf-8")
            home = Path(td) / "home"
            home.mkdir()
            (home / "atlas.db").write_bytes(b"")
            (home / "soup.db").write_bytes(b"")
            fake = mock.Mock(
                returncode=0,
                stdout=json.dumps({"answer": "Nexus sees 3 repos."}),
            )
            with mock.patch("subprocess.run", return_value=fake) as run_mock:
                out = nexus_seam.ask(
                    "nexus status",
                    code_dir=code,
                    home_dir=home,
                    python_exe=py,
                )
            self.assertEqual(out["answer"], "Nexus sees 3 repos.")
            argv = run_mock.call_args[0][0]
            env = run_mock.call_args[1]["env"]
            self.assertIsInstance(argv, list)
            self.assertEqual(argv[4], "status")
            self.assertEqual(env["KGIRL_LOCAL_ONLY"], "1")
            self.assertEqual(env["KGIRL_LIFE"], "0")
            self.assertNotIn("shell", run_mock.call_args[1])

    def test_reported_zero_counts_are_rejected_when_databases_have_rows(self):
        with tempfile.TemporaryDirectory() as td:
            atlas = Path(td) / "atlas.db"
            soup = Path(td) / "soup.db"
            db = sqlite3.connect(atlas)
            db.executescript(
                "create table repos(id integer);"
                "create table files(id integer);"
                "insert into repos values (1);"
                "insert into files values (1);"
            )
            db.close()
            db = sqlite3.connect(soup)
            db.execute("create table fragments(status text)")
            db.execute("insert into fragments values ('active')")
            db.commit()
            db.close()

            with self.assertRaisesRegex(RuntimeError, "atlas.db"):
                nexus_seam._guard_reported_counts(atlas, soup, 0, 1, 0)
            with self.assertRaisesRegex(RuntimeError, "soup.db"):
                nexus_seam._guard_reported_counts(atlas, soup, 1, 0, 0)
            nexus_seam._guard_reported_counts(atlas, soup, 1, 1, 0)

    def test_status_response_with_zero_counts_is_not_trusted(self):
        with tempfile.TemporaryDirectory() as td:
            code = Path(td) / "kgirl"
            (code / "src").mkdir(parents=True)
            py = Path(td) / "python3"
            py.write_text("", encoding="utf-8")
            home = Path(td) / "home"
            home.mkdir()
            atlas = home / "atlas.db"
            soup = home / "soup.db"
            db = sqlite3.connect(atlas)
            db.executescript(
                "create table repos(id integer);"
                "create table files(id integer);"
                "insert into repos values (1);"
                "insert into files values (1);"
            )
            db.close()
            db = sqlite3.connect(soup)
            db.execute("create table fragments(status text)")
            db.execute("insert into fragments values ('active')")
            db.commit()
            db.close()
            fake = mock.Mock(
                returncode=0,
                stdout=json.dumps(
                    {
                        "answer": "Nexus sees 0 indexed repos.",
                        "evidence": [],
                        "confidence": 1.0,
                        "counts": {
                            "repos": 0,
                            "active_fragments": 0,
                            "waiting_fragments": 0,
                        },
                    }
                ),
            )
            with mock.patch("subprocess.run", return_value=fake):
                out = nexus_seam.ask(
                    "nexus status",
                    code_dir=code,
                    home_dir=home,
                    python_exe=py,
                )
            self.assertEqual(out["confidence"], 0.0)
            self.assertIn("not trusted", out["answer"])

    def test_answers_are_not_cut_short(self):
        with tempfile.TemporaryDirectory() as td:
            code = Path(td) / "kgirl"
            (code / "src").mkdir(parents=True)
            py = Path(td) / "python3"
            py.write_text("", encoding="utf-8")
            home = Path(td) / "home"
            home.mkdir()
            (home / "atlas.db").write_bytes(b"")
            (home / "soup.db").write_bytes(b"")
            answer = "long answer " * 700
            fake = mock.Mock(
                returncode=0,
                stdout=json.dumps({"answer": answer}),
            )
            with mock.patch("subprocess.run", return_value=fake):
                out = nexus_seam.ask(
                    "nexus explain the whole thing",
                    code_dir=code,
                    home_dir=home,
                    python_exe=py,
                )
            self.assertEqual(out["answer"], " ".join(answer.split()))

    def test_missing_kgirl_copy_reports_plainly(self):
        with tempfile.TemporaryDirectory() as td:
            out = nexus_seam.ask(
                "nexus status", code_dir=Path(td) / "missing"
            )
            self.assertIn("can't find the local kgirl copy", out["answer"])


if __name__ == "__main__":
    unittest.main()
