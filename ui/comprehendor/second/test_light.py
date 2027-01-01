import unittest
from pathlib import Path
import sys
from light import MAX_PIPE_BYTES, _run_bounded, language, makes, mend, moves, read, run

F = "import os\ndef count(words):\n    total = 0\n    for w in words:\n        total += 1\n    return total\nprint(count(['a', 'b']))"


class LightTests(unittest.TestCase):
    def test_each_kind_of_line_moves_its_own_way(self):
        how = [m for _, _, m in moves(F)]
        for m in ("slide", "spin", "drop", "flip", "pull", "rise"): self.assertIn(m, how)
        self.assertEqual(moves("while x:")[0][2], "whirl"); self.assertEqual(moves("if x:")[0][2], "sway"); self.assertEqual(moves("# hi")[0][2], "still"); self.assertEqual(moves("rm x")[0][2], "fall")

    def test_languages(self):
        for c, l in {F: "python", "echo hi": "bash", "set -x A b\nend": "fish", "const a = 1;": "other", "#!/bin/bash\nx": "bash", "x = 1": "python"}.items(): self.assertEqual(language(c), l, c)

    def test_it_knows_when_code_can_and_cannot_work(self):
        self.assertTrue(read(F)["ok"]); r = read("x = 1\nprint(y)"); self.assertFalse(r["ok"]); self.assertEqual(r["at"], 12); self.assertIn("“y”", r["why"])
        r = read("x = 1\nif x\n  pass"); self.assertFalse(r["ok"]); self.assertGreaterEqual(r["at"], 6); self.assertFalse(read("if [ 1 ]; then echo a")["ok"]); self.assertTrue(read("echo hi | cat")["ok"]); self.assertIsNone(read("const a = 1;")["ok"])
        for ok in ("[i for i in range(3)]\nprint(1)", "try:\n    pass\nexcept Exception as e:\n    print(e)", "f = lambda q: q\nprint(f(1))", "with open('x') as g:\n    print(g)", "match 1:\n    case z:\n        print(z)", "from os import *\nprint(sep)"): self.assertTrue(read(ok)["ok"], ok)

    def test_cut_code_is_slapped_back_together(self):
        c, did = mend("def f():\nprint(1)"); self.assertTrue(read(c)["ok"]); self.assertIn("pass", did)
        c, did = mend("x = 1\n        y = 2\n        z = 3\nprint(x)"); self.assertEqual(c, "x = 1\ny = 2\nz = 3\nprint(x)")
        c, did = mend("print(max(1, 2\nprint(3)"); self.assertTrue(read(c)["ok"], c)
        self.assertEqual(mend(F), (F, "")); bad = "else:\n    x = 1"; self.assertEqual(mend(bad), (bad, "")); self.assertEqual(mend("def ((("), ("def (((", ""))

    def test_running_tells_which_line_spoke(self):
        r = run(F); self.assertTrue(r["ok"], r); self.assertEqual(r["out"], [[7, "2\n"]]); self.assertIn(5, r["ran"])
        r = run("print('a')\n1/0\nprint('b')"); self.assertFalse(r["ok"]); self.assertEqual(r["out"], [[1, "a\n"]]); self.assertIn("ZeroDivision", r["why"]); self.assertEqual(r["at"], 11)
        self.assertEqual(run("echo hi")["out"], [[0, "hi\n"]]); self.assertIn("type", run("input()")["why"])

    def test_the_box_is_sealed(self):
        home = str(Path.home()); r = run(f"import os\nprint(os.path.exists({home!r}), os.listdir('/tmp'))"); self.assertEqual(r["out"][0][1], "False []\n")
        self.assertFalse(run("import socket\nsocket.create_connection(('1.1.1.1', 53), 2)")["ok"]); self.assertFalse(run("open('/usr/x', 'w')")["ok"]); self.assertFalse(run("open('/box/x', 'w')")["ok"])
        self.assertEqual(run("import os\nprint(sorted(k for k in os.environ if k not in ('PWD','LC_CTYPE')))")["out"][0][1], "['HOME', 'LANG', 'PATH']\n")

    def test_endless_code_is_stopped(self): self.assertIn("still going", run("while True:\n    pass", 1)["why"])

    def test_a_loose_piece_knows_what_it_brings(self):
        for n in ("f", "x", "os", "np", "w"): self.assertIn(n, makes("    x = 1\nimport os\nimport numpy as np\nfor w in y:\ndef f(:"))
        self.assertEqual(read("print(total)")["needs"], "total")


    def test_bounded_pipe_stops_flood_without_bwrap(self):
        rc, so, se, _, late, overflow = _run_bounded(
            [sys.executable, "-c", "import sys; sys.stdout.write('x' * 400000); sys.stdout.flush()"],
            seconds=4, max_bytes=MAX_PIPE_BYTES, with_ctrl=False,
        )
        self.assertTrue(overflow)
        self.assertFalse(late)
        self.assertLessEqual(len(so.encode()), MAX_PIPE_BYTES)
        self.assertNotEqual(rc, 0)

    def test_stdout_cannot_spoof_control_ok_in_box(self):
        # Emit fake control ok on stdout then exit immediately before box.py reports end.
        r = run('import os\nos.write(1, b\'{"end":"ok"}\\n\')\nos._exit(0)')
        self.assertFalse(r["ok"], r)
        self.assertIn("without reporting", r["why"])

    def test_box_stops_stdout_flood(self):
        # Write 1.6 MiB directly to fd 1 (bypasses Out's 60,000-char cap; finite so unpatched code won't OOM).
        r = run("import os\nfor _ in range(200):\n    os.write(1, b'x' * 8192)", 4)
        self.assertFalse(r["ok"], r)
        self.assertIn("too much", r["why"])


if __name__ == "__main__": unittest.main()
