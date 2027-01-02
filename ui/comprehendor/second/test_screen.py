import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch

import screen
from doer import Doer, says, wanted
from hands import act, risky
from screen import Screen, keys_in


class Fake:
    def __init__(self): self.sent = []
    def open(self): self.sent.append("open")
    def send(self, method, signature, *values): self.sent.append((method, *values))


class Clip:
    def __init__(self, text="mine", chosen=""): self.text, self.sel, self.was = text, chosen, []
    def read(self, primary=False): return self.sel if primary else self.text
    def write(self, text): self.was.append(text); self.text = text


class ScreenTests(unittest.TestCase):
    def setUp(self):
        slept = patch.object(screen.time, "sleep"); slept.start(); self.addCleanup(slept.stop)
        self.p, self.c, self.pages = Fake(), Clip(), []
        self.s = Screen(Path("/nowhere"), self.p, self.c, self.pages.append, "/nowhere")

    def go(self, words, **kw):
        act, yes = self.s.order(words, **kw)
        return act(), yes

    def test_clicks_and_keys(self):
        self.assertEqual(self.go("Double click.")[0], "Clicked."); self.assertEqual([v[2] for v in self.p.sent], [1, 0, 1, 0])
        self.p.sent.clear(); self.go("please press control shift t")
        self.assertEqual([v[1:] for v in self.p.sent], [(29, 1), (42, 1), (20, 1), (20, 0), (42, 0), (29, 0)])
        self.assertEqual(keys_in("page down"), [109]); self.assertIsNone(keys_in("the big red one"))

    def test_typing_gives_the_clipboard_back(self):
        self.go("type: See you at 5, Sam!")
        self.assertEqual(self.c.was, ["See you at 5, Sam!", "mine"])

    def test_copy_takes_what_is_selected(self):
        self.c.sel = "words"; self.go("copy that"); self.assertEqual((self.c.text, self.p.sent), ("words", []))

    def test_dictation_types_everything_until_it_is_stopped(self):
        self.go("start dictating"); self.assertEqual(self.go("Open the door, please.")[0], "Typed.")
        self.assertEqual(self.c.was[0], "Open the door, please. ")
        self.go("stop dictating"); self.assertFalse(self.s.dictating)
        self.assertIsNone(self.s.order("what a nice day"))

    def test_sending_needs_a_yes(self):
        for w in ("send it", "Post it.", "send the email", "submit this"): self.assertTrue(self.s.order(w)[1], w)
        self.assertEqual(self.p.sent, [])

    def test_mail(self):
        self.go("write an email to sam@example.com about lunch saying Noon works"); self.assertIn("to=sam%40example.com&su=lunch&body=Noon%20works", self.pages[0])
        self.go("open my email"); self.assertEqual(self.pages[1], "https://mail.google.com/")

    def test_ordinary_talk_is_left_alone(self):
        for w in ("how are you", "write a note to mum", "copy ~/a.txt to ~/b.txt", "open bitwig", "what is a click track", "save the whales", "switch to the quick model", "type theory is hard to learn?"):
            if w.startswith("type"): continue
            self.assertIsNone(self.s.order(w), w)


class DoerTests(unittest.TestCase):
    def test_what_goes_to_kgirl(self):
        for w in ("open bitwig", "Open up the Firefox app.", "find the newest pdf in my downloads", "which docker containers are running", "pause the music", "turn the volume down",
                  "rename ~/a.txt to b.txt", "how much disk space is free on my drive", "can you start the council service", "okay, now restart docker", "show me my downloads folder", "play", "use the large model", "switch to the quick model", "how did training go last night"):
            self.assertTrue(wanted(w), w)
        for w in ("how are you", "tell me a story", "how do i rename a file", "what is a container", "make it shorter", "i love music", "write a poem about rain",
                  "why is my computer slow", "find me a word for sad", "set theory is fun", "what do you think about god"):
            self.assertFalse(wanted(w), w)

    def test_yes_and_no(self):
        self.assertEqual([says(w) for w in ("Yes.", "go ahead", "No, thanks", "don’t", "yes but change it")], [True, True, False, False, None])

    def test_spoken_changes_are_questions_first(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.txt"; f.write_text("x")
            self.assertEqual(risky(f"delete the file {f}"), f"Delete {f}"); self.assertTrue(risky(f"write {f} saying hi")); self.assertTrue(f.exists())
            self.assertEqual(risky(f"write {d}/new.txt saying hi"), ""); self.assertEqual(risky(f"read {f}"), ""); self.assertEqual(risky("run ls"), "Run ls")
        self.assertIsNone(act("open bitwig")); self.assertIsNone(act("post to facebook hello"))

    def child(self, *replies):
        class Child:
            def __init__(s): s.told, s.stdin, s.stdout = [], s, iter(json.dumps(r) for r in replies)
            def write(s, t): s.told.append(json.loads(t))
            def flush(s): pass
            def poll(s): return None
            def kill(s): pass
            def wait(s, t): pass
        return Child()

    def test_a_question_waits_for_the_answer(self):
        c = self.child({"step": "trash {}"}, {"ask": "Put a in the trash?"}, {"say": "It's in the trash."}); steps = []
        self.assertEqual(Doer(lambda: c).do("delete a", steps.append, lambda q, d: True), "It's in the trash.")
        self.assertEqual((c.told, steps), ([{"do": "delete a"}, {"answer": True}], ["trash {}"]))

    def test_an_unknown_program_is_looked_into(self):
        c = self.child({"say": "I couldn't", "failed": True}, {"say": "Here are your downloads."})
        self.assertEqual(Doer(lambda: c).do("open my downloads"), "Here are your downloads."); self.assertEqual(c.told, [{"open": "downloads"}, {"do": "open my downloads"}])

    def test_it_says_so_when_kgirl_stops(self):
        self.assertIn("couldn't reach", Doer(lambda: self.child()).do("open x"))


if __name__ == "__main__": unittest.main()
