from __future__ import annotations

import json
import unittest
import urllib.error
from unittest import mock

from kgirl.harness.llm.base import BackendError, Message
from kgirl.harness.llm.openai_backend import OpenAICompatBackend


class FakeResp:
    def __init__(self, payload, status=200):
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


REPLY = {
    "id": "chatcmpl-1",
    "model": "qwen4-judge",
    "choices": [{"message": {"role": "assistant", "content": "verdict: pass"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 7, "completion_tokens": 3},
}


class TestOpenAICompatBackend(unittest.TestCase):
    def setUp(self):
        self.backend = OpenAICompatBackend("http://127.0.0.1:8092/", model="qwen4-judge", name="judge")

    def test_complete_parses_reply(self):
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["url"] = req.full_url
            seen["payload"] = json.loads(req.data.decode("utf-8"))
            return FakeResp(REPLY)

        with mock.patch("kgirl.harness.llm.openai_backend.urllib.request.urlopen", side_effect=fake_urlopen):
            out = self.backend.complete("you are a judge", [Message("user", "rate this")],
                                        max_tokens=64, temperature=0.0, stop=["END"])
        self.assertEqual(seen["url"], "http://127.0.0.1:8092/v1/chat/completions")
        self.assertEqual(seen["payload"]["messages"][0], {"role": "system", "content": "you are a judge"})
        self.assertEqual(seen["payload"]["messages"][1], {"role": "user", "content": "rate this"})
        self.assertEqual(seen["payload"]["max_tokens"], 64)
        self.assertEqual(seen["payload"]["stop"], ["END"])
        self.assertEqual(out.text, "verdict: pass")
        self.assertEqual(out.backend, "judge")
        self.assertEqual(out.model, "qwen4-judge")
        self.assertEqual(out.input_tokens, 7)
        self.assertEqual(out.output_tokens, 3)
        self.assertEqual(out.stop_reason, "stop")

    def test_format_becomes_json_schema(self):
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["payload"] = json.loads(req.data.decode("utf-8"))
            return FakeResp(REPLY)

        schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
        with mock.patch("kgirl.harness.llm.openai_backend.urllib.request.urlopen", side_effect=fake_urlopen):
            self.backend.complete("", [Message("user", "x")], format=schema)
        self.assertEqual(seen["payload"]["response_format"]["type"], "json_schema")
        self.assertEqual(seen["payload"]["response_format"]["json_schema"]["schema"], schema)

    def test_available_probes_health(self):
        with mock.patch("kgirl.harness.llm.openai_backend.urllib.request.urlopen", return_value=FakeResp({}, 200)):
            self.assertTrue(self.backend.available())
        with mock.patch("kgirl.harness.llm.openai_backend.urllib.request.urlopen",
                        side_effect=urllib.error.URLError("refused")):
            self.assertFalse(self.backend.available())

    def test_call_failure_raises_backend_error(self):
        with mock.patch("kgirl.harness.llm.openai_backend.urllib.request.urlopen",
                        side_effect=urllib.error.URLError("refused")):
            with self.assertRaises(BackendError):
                self.backend.complete("", [Message("user", "x")])


if __name__ == "__main__":
    unittest.main()
