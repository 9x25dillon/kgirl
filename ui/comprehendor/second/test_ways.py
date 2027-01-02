import json, tempfile, unittest
from pathlib import Path
from myself import Myself
from ways import KINDS, Ways, exact, reckon

PARTS = 'window.KGIRL={"things":{"truth":{"plain":"Writes down claims.","own":"","held":"","leans":["agency"],"needs":[],"path":"src/kgirl/truth"},"harness.atlas":{"plain":"A map of the code.","own":"","held":"","leans":[],"needs":["truth"],"path":"src/kgirl/harness/atlas"}}}'


class WaysTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.addCleanup(self.td.cleanup)
        self.f = Path(self.td.name) / "k.js"; self.f.write_text(PARTS); self.w = self.new()
    def new(self): w = Ways(self.td.name, self.f); w.me = Myself(self.td.name); return w

    def test_sums_are_exact_and_other_things_are_not_sums(self):
        for q, a in {"15% of 240": "36", "what's 12 x 12?": "144", "1,200 + 34.5": "1,234.5", "sqrt 81 + 1": "10", "2^10": "1,024", "7 divided by 2": "3.5", "0.1+0.2": "0.3", "-5 + 3": "-2"}.items(): self.assertEqual(reckon(q), a, q)
        for q in ("2026-12-29", "1.5.3", "42", "9**9**9", "1/0", "__import__('os')", "call me at 5", "(1", "version 3"): self.assertIsNone(reckon(q), q)

    def test_recognises_each_way(self):
        for q, k in {"hey how are you": "talk", "what is 3 * 4": "reckon", "keep: milk": "keep", "remember that the key is blue": "keep", "what did I keep": "keep",
                     "what is the atlas": "part", "what does truth do in kgirl": "part", "tell me the truth": "talk", "how is kgirl doing": "part", "write a python script": "code",
                     "implement a stack": "code", "refactor the parser": "code", "add a test for the parser": "code", "fix the bug in login": "code", "how do i fix a tire": "steps",
                     "write a note to mum": "write", "~/a b.txt": "paper", "cut up /home/x/y.md": "paper", "and/or": "talk", "how do i tie a tie": "steps", "word " * 120: "read", "when i say tidy, fix it": "teach", "": "", "do you remember me": "talk"}.items():
            self.assertEqual(self.w.recognise(q), k, q)

    def test_every_hint_leads_where_it_says(self):
        for k, (_, hint, tools) in KINDS.items():
            if k != "read": self.assertEqual(self.w.recognise(hint), k, hint)

    def test_tools_and_confidence_grow_with_use_and_stay(self):
        self.assertEqual((self.w.handles(), self.w.tools("write"), self.w.sure("write")), ([], [], 0)); self.assertTrue(self.w.others("write"))
        for _ in range(4): self.w.use("write")
        w = self.new(); self.assertEqual(w.handles(), ["write"]); self.assertIn("shorter", w.tools("write")); self.assertEqual(w.others("write"), []); self.assertGreater(w.comfort(), 0)

    def test_a_correction_is_learned(self):
        self.assertEqual(self.w.recognise("poem about rain"), "talk")
        self.w.use("talk"); self.w.wrong("talk", "write", "poem about rain"); w = self.new()
        self.assertEqual(w.recognise("poem about the sea"), "write"); self.assertNotIn("rain", w.path.read_text())

    def test_taught_ways(self):
        self.assertIn("Learned", self.w.direct("When I say tidy, fix the spelling", "teach")); w = self.new()
        self.assertEqual(w.recognise("tidy teh cat"), "tidy"); self.assertEqual(w.handles(), ["tidy"])
        self.assertIn("already", w.direct("when i say write, x", "teach")); w.direct("stop doing tidy", "talk"); self.assertNotIn("tidy", w.taught)
        self.assertIn("tidy", w.gone[-1])

    def test_kept_things_survive_and_letting_go_can_be_undone(self):
        self.w.direct("keep: one", "keep"); self.w.direct("remember that two", "keep"); w = self.new()
        self.assertEqual(w.direct("what did I keep", "keep"), "1. one\n2. two")
        w.direct("let go of 1", "keep"); self.assertEqual(w.kept, ["two"]); w.direct("bring it back", "keep"); self.assertEqual(w.kept, ["two", "one"])
        self.assertIn("nothing", w.direct("let go of 9", "keep"))

    def test_parts_come_from_the_real_map(self):
        a = self.w.direct("what is truth in kgirl", "part"); self.assertIn("agency", a); self.assertIn("src/kgirl/truth", a)

    def test_damage_is_set_aside_and_file_is_private(self):
        self.w.use("talk"); self.assertEqual(self.w.path.stat().st_mode & 0o777, 0o600)
        self.w.path.write_text('{"uses": precious'); w = self.new(); w.use("talk")
        self.assertEqual([p.read_text() for p in Path(self.td.name).glob("*unreadable*")], ['{"uses": precious'])

    def test_simple_changes_are_exact(self):
        self.assertEqual(exact("Ab\ncd", "make this all capital letters"), "AB\nCD"); self.assertEqual(exact("b\nA", "sort these"), "A\nb"); self.assertEqual(exact("a\nb", "number them"), "1. a\n2. b"); self.assertIsNone(exact("a", "make it kinder"))


if __name__ == "__main__": unittest.main()
