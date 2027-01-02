import json, tempfile, unittest
from pathlib import Path
from myself import *


class TestMyself(unittest.TestCase):
    def setUp(self): self.d = tempfile.TemporaryDirectory(); self.m = Myself(self.d.name)
    def tearDown(self): self.d.cleanup()

    def test_nothing_changes_until_yes_and_nothing_is_lost(self):
        m = self.m; a = m.lines(); shown = m.propose(plainly(a, "be slower when I'm typing"), "be slower when I'm typing")
        self.assertIn("now    1", shown); self.assertEqual(m.lines(), a); self.assertFalse(m.path.exists())
        m.yes(); self.assertLess(m.now({"typing": 1})["speed"], 1); self.assertEqual(m.now({})["speed"], 1)
        again = Myself(self.d.name); self.assertEqual(again.lines(), m.lines())
        m.back(); self.assertEqual(m.lines(), a); m.forward(); self.assertNotEqual(m.lines(), a); m.first(); self.assertEqual(m.lines(), a); m.back(); self.assertNotEqual(m.lines(), a); self.assertEqual(len(m.versions), 3)
        self.assertEqual(m.path.stat().st_mode & 0o777, 0o600)

    def test_no(self): self.m.propose({"size": "1.5"}, "x"); self.m.no(); self.assertIn("not offering", self.m.yes()); self.assertEqual(self.m.at, 0)

    def test_it_cannot_reach_anything_else(self):
        for bad in ("__import__('os')", "open('/etc/passwd')", "(1).__class__", "[1]", "9**9**9", "lambda: 1", "'a'", "min(key=1)", "sin", "x:=1", "1;2", "", "1e999", "sin(*[1])", "f'{1}'", "9999999", "max()", "typing.x", "1 if 1", "(" * 200, "-" * 300 + "1"):
            with self.assertRaises(Wrong, msg=bad): self.m.propose({"speed": bad}, "x")
        for name in ("microphone", "ask", "touchable"):
            with self.assertRaises(Wrong): self.m.propose({name: "1"}, "x")
        with self.assertRaises(Wrong): self.m.propose({"speed": "1/typing"}, "x")
        with self.assertRaises(Wrong): self.m.propose({"speed": "min(1)"}, "x")
        self.assertIsNone(self.m.offer)

    def test_limits_always_hold(self):
        self.assertIn("limit", self.m.propose({"size": "50", "light": "0"}, "x")); self.m.yes(); n = self.m.now({}); self.assertEqual((n["size"], n["light"]), (1.8, .45))
        with self.assertRaises(Wrong): self.m.propose({"size": "60"}, "x")
        self.assertTrue(all(LINES[k][1] <= v <= LINES[k][2] for k, v in self.m.now({"time": float("nan")}).items()))

    def test_plain_words(self):
        o = self.m.lines(); p = lambda s: plainly(o, s)
        self.assertGreater(float(p("be faster")["speed"]), 1); self.assertLess(float(p("you're too big")["size"]), 1); self.assertGreater(float(p("be a little slower")["speed"]), float(p("be much slower")["speed"]))
        self.assertEqual(p("turn blue at night")["hue"], "0.6 if night else 0.957"); self.assertEqual(set(p("be bigger and greener") or p("be bigger and green")), {"size", "hue", "colour", "light"})
        for s in ("pulse like a heartbeat", "be faster when the moon is out", "be slower when I'm not typing", "be blue every hour", "be as big as a house", "turn red when i type fast", "be slower when i'm typing and hurt"): self.assertIsNone(p(s), s)

    def test_knows_when_its_about_itself(self):
        yes = ["be slower when I'm typing", "why did you do that?", "how do you work", "How do you eat?", "show me your larder", "go back", "turn blue", "you're too fast", "be yourself again", "make your outline thicker", "what are you made of?", "speed = 2", "be a star", "pulse gently like a heartbeat", "cycle through the rainbow", "grow when i feed you", "get bigger the more you have eaten"]
        no = ["how do you make bread", "how do you grow tomatoes", "be honest with me", "yes", "no", "make it bigger", "write a note about blue", "how do you spell necessary", "go to the shop", "what is a star", "12*4", "lean on the wall", "breathe life into this sentence", "shrink the image", "turn this into a poem about red", "how do you work out 15% of 240"]
        for s in yes: self.assertTrue(self.m.mine(s), s)
        for s in no: self.assertFalse(self.m.mine(s), s)
        self.m.propose({"size": "1.2"}, "x"); self.assertTrue(self.m.mine("Yes.")); self.assertTrue(self.m.mine("no"))

    def test_reads_itself(self):
        self.assertIn("myself.py", self.m.made()); self.assertIn("larder.py", self.m.made()); self.assertEqual(self.m.show("larder")[0], "code"); self.assertEqual(self.m.show("second")[0], "paper"); self.assertIn("no part", self.m.show("../../etc/passwd")[1])
        self.assertIn("larder.py", [g[1] for g in self.m.reading("how do you eat text")]); self.m.did("became", "I changed"); self.assertIn("myself.py, line", self.m.why())

    def test_damaged_is_set_aside(self):
        for bad in ('{"at": 9, "versions": []}', "junk", json.dumps({"at": 0, "versions": [{"lines": {"speed": "open('x')"}, "why": "", "from": -1}]})):
            self.m.path.write_text(bad); m = Myself(self.d.name); self.assertEqual(m.at, 0); self.assertEqual(m.now({})["speed"], 1)
        self.assertEqual(len(list(Path(self.d.name).glob("*unreadable*"))), 3)

    def test_answers(self):
        self.assertEqual(Myself.parse("```\nsize = 1 + 0.1 * sin(time)  # soft\n```"), {"size": "1 + 0.1 * sin(time)"})
        for a in ("cannot", "I think so"):
            with self.assertRaises(Wrong): Myself.parse(a)


if __name__ == "__main__": unittest.main()
