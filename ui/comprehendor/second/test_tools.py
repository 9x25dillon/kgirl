import os, tempfile, unittest
from pathlib import Path
from unittest import mock

import nexus_seam, tools
from ways import Ways

FOUND = {"sure": True, "notes": [], "tools": [
    {"name": "health", "title": "Check that everything works", "lacks": [], "file": False, "project": False},
    {"name": "code", "title": "Preview a code change in this folder", "lacks": [], "file": False, "project": True},
    {"name": "data", "title": "Analyse a data file", "lacks": ["sqlmodel"], "file": True, "project": False}]}


class ToolsTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory(); self.addCleanup(td.cleanup); self.td = td.name
        self.w = Ways(self.td, Path(self.td) / "none.js"); self.opened = []
        self.w.launcher = lambda argv, cwd, title, hold: self.opened.append((argv, cwd, title))
        p = mock.patch.object(tools, "_ask_morph", side_effect=lambda q: self.asked.append(q) or FOUND)
        self.asked = []; p.start(); self.addCleanup(p.stop)
    def say(self, t): return self.w.direct(t, self.w.recognise(t))

    def test_only_a_request_to_kgirl_is_one(self):
        for q in ("kgirl, help me check my setup", "hey kgirl help me write a report", "use kgirl to find trends", "which kgirl tool should I use to chart this"):
            self.assertEqual(self.w.recognise(q), "tools", q)
        for q in ("help me move house", "how is kgirl doing", "tell kgirl to index the notes", "open number 1", "open the first one"):
            self.assertNotEqual(self.w.recognise(q), "tools", q)

    def test_nothing_opens_until_they_pick(self):
        said = self.say("kgirl, help me check my setup")
        self.assertEqual(self.asked, ["check my setup"]); self.assertIn("1. Check that everything works.", said); self.assertEqual(self.opened, [])
        self.assertIn("Opened", self.say("open number one")); self.assertEqual(self.opened[0][0][-4:], ["kgirl.unified", "morph", "open", "health"])

    def test_it_asks_for_a_folder_and_refuses_a_missing_package(self):
        self.say("kgirl, help me fix a bug")
        self.assertIn("Which project folder", self.say("open number 2")); self.assertIn("sqlmodel", self.say("open the third one")); self.assertIn("only 3", self.say("open number 5")); self.assertEqual(self.opened, [])
        home = Path.home()
        self.assertIn("Opened", self.say("open number 2 in " + str(home))); self.assertEqual(self.opened[0][1], str(home))

    def test_a_secret_folder_stays_closed(self):
        self.say("kgirl, help me fix a bug"); self.say("open number 2 in ~/.ssh"); self.assertEqual(self.opened, [])

    def test_unified_kgirl_is_found_in_either_layout(self):
        for inside in ("src/kgirl", "kgirl"):
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / inside).mkdir(parents=True); self.assertEqual(nexus_seam.kgirl_source(d), (Path(d) / inside).parent)
        with tempfile.TemporaryDirectory() as d: self.assertIsNone(nexus_seam.kgirl_source(d))

    def test_the_real_build_answers(self):
        source = nexus_seam.kgirl_source()
        if source is None or not (source / "kgirl/morph").is_dir() or not nexus_seam.DEFAULT_PYTHON.exists(): self.skipTest("no kgirl-unified here")
        with mock.patch.dict(os.environ, {"XDG_STATE_HOME": self.td}): found = REAL("check my installation")
        self.assertEqual(found["tools"][0]["name"], "health")


REAL = tools._ask_morph
if __name__ == "__main__":
    unittest.main()
