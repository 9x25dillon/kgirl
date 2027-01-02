"""remote_small: pocket when healthy, else local, else None. Fakes only: no sockets, no Ollama, no ~/.kgirl."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from kgirl.harness.llm import remote_small as rs


class FakeBackend:
    name = "fake"

    def __init__(self, model, host, up):
        self.model, self.host, self.up, self.probes = model, host, up, 0

    def available(self):
        self.probes += 1
        return self.up


class Setup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name) / "pocket.json"
        env = mock.patch.dict(os.environ, {"KGIRL_POCKET_STATE": str(self.state), "KGIRL_HOME": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("KGIRL_POCKET_HOST", None)
        self.up = {"pocket": True, "local": True}
        self.built: list[FakeBackend] = []

        def make(model, host=None):
            b = FakeBackend(model, host, self.up["pocket" if host else "local"])
            self.built.append(b)
            return b

        patch = mock.patch.object(rs, "_make", make)
        patch.start()
        self.addCleanup(patch.stop)
        rs.reset()
        self.addCleanup(rs.reset)

    def write(self, **kw):
        now = time.time()
        self.state.write_text(json.dumps({"up": True, "model": "llama3.2:3b", "last_ok": now, "written": now, **kw}))

    def pocket(self):
        return [b for b in self.built if b.host]


class RoutingTests(Setup):
    def test_healthy_pocket_wins(self):
        self.write()
        b = rs.remote_small("classify")
        self.assertEqual((b.model, b.host), ("llama3.2:3b", "http://127.0.0.1:11435"))

    def test_pocket_down_falls_back_to_local(self):
        self.write()
        self.up["pocket"] = False
        b = rs.remote_small("summary")
        self.assertEqual((b.model, b.host), ("qwen2.5-coder:1.5b", None))

    def test_both_down_gives_none(self):
        self.write()
        self.up.update(pocket=False, local=False)
        self.assertIsNone(rs.remote_small("title"))

    def test_the_model_named_in_the_state_file_is_used(self):
        self.write(model="qwen2.5:3b")
        self.assertEqual(rs.remote_small("scout").model, "qwen2.5:3b")

    def test_host_can_be_overridden(self):
        self.write()
        os.environ["KGIRL_POCKET_HOST"] = "http://127.0.0.1:12345"
        self.assertEqual(rs.remote_small("scout").host, "http://127.0.0.1:12345")

    def test_unknown_purpose_is_an_error(self):
        with self.assertRaises(ValueError):
            rs.remote_small("chat")

    def test_backends_are_reused_so_their_backoff_survives(self):
        self.write()
        a, b = rs.remote_small("classify"), rs.remote_small("title")
        self.assertIs(a, b)
        self.assertEqual(len(self.built), 1)


class PocketStateTests(Setup):
    def test_a_resting_phone_is_not_probed_at_all(self):
        self.write(up=False)
        b = rs.remote_small("classify")
        self.assertEqual(b.model, "qwen2.5-coder:1.5b")
        self.assertEqual(self.pocket(), [])   # not even constructed, so no probe, no socket

    def test_no_state_file_means_probe(self):
        self.assertFalse(self.state.exists())
        self.assertEqual(rs.remote_small("classify").host, "http://127.0.0.1:11435")
        self.assertEqual(self.pocket()[0].probes, 1)

    def test_a_stale_file_is_not_trusted_either_way(self):
        old = time.time() - 3600
        self.state.write_text(json.dumps({"up": False, "last_ok": old, "written": old}))
        self.assertEqual(rs.remote_small("classify").host, "http://127.0.0.1:11435")
        self.state.write_text(json.dumps({"up": True, "last_ok": old, "written": old}))
        self.pocket()[0].up = False
        self.assertEqual(rs.remote_small("classify").host, None)   # probed, found down, went local

    def test_garbage_file_means_probe(self):
        for text in ("", "not json", "[]", '{"written": "soon"}'):
            with self.subTest(text=text):
                self.state.write_text(text)
                self.assertEqual(rs.read_state()[0], "unknown")

    def test_up_state_still_checks_the_backend(self):
        self.write()
        self.up["pocket"] = False
        rs.remote_small("classify")
        self.assertEqual(self.pocket()[0].probes, 1)


class NoSocketsTests(unittest.TestCase):
    def test_module_opens_no_sockets_and_names_only_loopback(self):
        text = Path(rs.__file__).read_text()
        for word in ("socket", "urlopen", "urllib", "requests", "httpx", "http.client"):
            self.assertNotIn(word, text.replace("sockets", ""))
        self.assertIn("127.0.0.1:11435", text)


if __name__ == "__main__":
    unittest.main()
