"""Lane E item 4: Metabolism episodes keyed by correlation_id and driven by the Hermes bus (mind.chat.*)."""

import unittest

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness.hermes import Bus
from kgirl.harness.metabolism import Metabolism


class BusEpisodeTests(unittest.TestCase):
    def setUp(self):
        self.bus, self.m = Bus(), Metabolism(None)
        self.m.attach(self.bus)

    def end(self, start, ok=True, elapsed=1.0, kind="chat"):
        self.bus.publish("mind.chat.end", {"conv": 1, "kind": kind, "ok": ok, "elapsed": elapsed, "steps": 1},
                         "mind", parent=start)

    def stream(self, start, inp, out, backend="ollama"):
        self.bus.publish("llm.stream.end", {"role": "chat", "model": "m", "backend": backend, "input_tokens": inp,
                                            "output_tokens": out, "done_reason": "stop"}, "router", parent=start)

    def test_a_chat_is_one_episode_with_tokens_from_stream_end(self):
        start = self.bus.publish("mind.chat.start", {"conv": 1, "kind": "chat", "role": "chat", "model": "m"}, "mind")
        self.stream(start, 3000, 1000)
        self.assertEqual(self.m.state.t, 0)                       # still open
        self.end(start)
        self.assertEqual(self.m.state.t, 1)
        row = self.m.history[-1]
        self.assertEqual(row["kind"], "chat")
        self.assertAlmostEqual(row["work"], 4000 / 20000)
        self.assertEqual(row["obs"][0], 1.0)

    def test_two_interleaved_correlation_ids_are_two_episodes(self):
        a = self.bus.publish("mind.chat.start", {"conv": 1, "kind": "chat"}, "mind")
        b = self.bus.publish("mind.chat.start", {"conv": 2, "kind": "build"}, "mind")
        self.stream(a, 1000, 1000)
        self.stream(b, 5000, 3000)
        self.stream(a, 500, 500)
        self.end(b, ok=False, kind="build")
        self.assertEqual(self.m.state.t, 1)                       # only b closed
        self.assertEqual(self.m.history[-1]["kind"], "build")
        self.assertAlmostEqual(self.m.history[-1]["work"], 8000 / 20000)
        self.assertEqual(self.m.history[-1]["obs"][0], 0.0)       # ok=False is a failed outcome
        self.end(a)
        self.assertEqual(self.m.state.t, 2)
        self.assertEqual(self.m.history[-1]["kind"], "chat")
        self.assertAlmostEqual(self.m.history[-1]["work"], 3000 / 20000)

    def test_an_atlas_lookup_leaves_reserve_f_unchanged(self):
        before = self.m.state.F
        start = self.bus.publish("mind.chat.start", {"conv": 1, "kind": "chat"}, "mind")
        self.stream(start, 0, 0, backend="atlas")
        self.end(start)
        self.assertEqual(self.m.state.F, before)
        self.assertEqual(self.m.state.t, 0)
        self.assertEqual(self.m.history, [])

    def test_a_free_assistant_atlas_answer_is_also_skipped(self):
        before = self.m.state.F
        ask = self.bus.publish("assistant.ask", {"q": "blast radius of x"}, "user")
        self.bus.publish("assistant.answer", {"backend": "atlas"}, "assistant", parent=ask)
        self.assertEqual((self.m.state.t, self.m.state.F), (0, before))

    def test_atlas_beside_a_real_model_call_still_counts(self):
        start = self.bus.publish("mind.chat.start", {"conv": 1, "kind": "ask"}, "mind")
        self.stream(start, 0, 0, backend="atlas")
        self.stream(start, 800, 200)
        self.end(start)
        self.assertEqual(self.m.state.t, 1)
        self.assertAlmostEqual(self.m.history[-1]["work"], 1000 / 20000)

    def test_nested_assistant_verbs_do_not_close_a_mind_episode_early(self):
        start = self.bus.publish("mind.chat.start", {"conv": 1, "kind": "ask"}, "mind")
        ask = self.bus.publish("assistant.ask", {"q": "x"}, "assistant", parent=start)
        self.bus.publish("llm.complete.reply", {"backend": "ollama", "input_tokens": 100, "output_tokens": 50},
                         "router", parent=ask)
        self.bus.publish("assistant.answer", {"backend": "ollama"}, "assistant", parent=ask)
        self.assertEqual(self.m.state.t, 0)                       # the Mind turn is still open
        self.end(start, kind="ask")
        self.assertEqual(self.m.state.t, 1)
        self.assertAlmostEqual(self.m.history[-1]["work"], 150 / 20000)

    def test_an_event_from_an_unknown_correlation_is_ignored(self):
        a = self.bus.publish("mind.chat.start", {"conv": 1, "kind": "chat"}, "mind")
        b = self.bus.publish("mind.chat.start", {"conv": 2, "kind": "chat"}, "mind")
        stray = self.bus.publish("something.else", {}, "x")
        self.bus.publish("llm.stream.end", {"backend": "ollama", "input_tokens": 9000, "output_tokens": 0}, "r",
                         parent=stray)
        self.end(a)
        self.end(b)
        self.assertTrue(all(h["work"] == 0.0 for h in self.m.history))

    def test_many_abandoned_episodes_are_bounded(self):
        for _ in range(200):
            self.bus.publish("mind.chat.start", {"conv": 1, "kind": "chat"}, "mind")
        self.assertLessEqual(len(self.m._eps), 64)


if __name__ == "__main__":
    unittest.main()
