import tempfile, unittest
from pathlib import Path
from larder import Larder, bites


class LarderTests(unittest.TestCase):
    def setUp(self): self.td = tempfile.TemporaryDirectory(); self.addCleanup(self.td.cleanup); self.l = Larder(self.td.name)

    def test_it_answers_from_what_it_ate_and_only_when_it_bears_on_it(self):
        self.l.eat("Garden notes\nThe tomatoes need watering every second morning.\nThe shed key hangs behind the blue pot."); self.l.eat("Router setup\nThe spare router lives in the hall cupboard.")
        l = Larder(self.td.name); self.assertIn("blue pot", l.find("where is the shed key")[0][1]); self.assertEqual(l.find("where's the spare router")[0][0], "Router setup")
        for q in ("hello there", "what is the capital of france", "how are you"): self.assertEqual(l.find(q), [], q)

    def test_it_refuses_secrets_and_keeps_no_trace(self):
        for s in ("sk-" + "ant-" + "a" * 30, "whsec_" + "b" * 30, "password: hunter2hunter2", "ghp_" + "c" * 36, "-----BEGIN " + "PRIVATE KEY-----"):
            ok, why = self.l.eat("my notes\n" + s); self.assertFalse(ok, s)
        self.assertEqual(self.l.meals, []); self.assertTrue(self.l.eat("the secret of good bread is time")[0])

    def test_it_refuses_prefixed_and_bearer_secrets(self):
        for s in (
            "client_secret=supersecret123",
            "db_password=hunter2hunter2",
            "api_token=abcdefgh1234",
            "Authorization: Bearer abcdefghijklmnopqrstuvwxyz",
            "postgres://admin:supersecret@db.internal:5432/app",
            "glpat-1234567890abcdefghij",
            "https://hooks.slack.com/services/T00000000/B00000000/XXXXXXXXXXXXXXXXXXXX",
        ):
            ok, _ = self.l.eat("notes\n" + s)
            self.assertFalse(ok, s)
        self.assertEqual(self.l.meals, [])
        self.assertTrue(self.l.eat("the secret of good bread is time")[0])

    def test_it_grows_and_can_give_it_back(self):
        a = self.l.size(); self.l.eat("x" * 5000 + " y"); self.assertGreater(self.l.size(), a); self.assertFalse(self.l.eat("x" * 5000 + " y")[0])
        self.assertIn("1. xxx", self.l.command("what have you eaten?")); self.l.command("spit out 1"); self.assertEqual(self.l.meals, []); self.l.command("swallow it again"); self.assertEqual(len(Larder(self.td.name).meals), 1)
        self.l.taste(10); self.assertLess(self.l.size(), 1); self.assertIsNone(self.l.command("hello"))

    def test_bites_lose_nothing(self):
        t = "One two. " * 200 + "\n\nnew part\nline " + "z" * 1500; self.assertEqual("".join("".join(bites(t)).split()), "".join(t.split())); self.assertTrue(all(len(b) <= 701 for b in bites(t)))

    def test_damage_is_set_aside_and_private(self):
        self.l.eat("hello world"); self.assertEqual(self.l.path.stat().st_mode & 0o777, 0o600); self.l.path.write_text("{precious"); Larder(self.td.name).taste(1)
        self.assertEqual([p.read_text() for p in Path(self.td.name).glob("*unreadable*")], ["{precious"])


if __name__ == "__main__": unittest.main()
