"""Lane A of the Round-3 upgrade (stability & GPU). Offline: no model, no Ollama, no GPU.

1 one window per model · 2 the GPU gate · 3 backend health lock, stream usage, `format` · 4 bus episodes ·
5 the heavy lock handed back during approvals · 6 console server fixes · 7 mid-turn refit · 8 CLI wiring.
"""

import io
import json
import os
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import tests.harness.lane_a  # noqa: F401  (sys.path)
from kgirl.harness.hermes.bus import Bus
from kgirl.harness.hermes.router import BUILD, CHAT, JEV, SCOUT, SMITH, Router
from kgirl.harness.llm import gpu
from kgirl.harness.llm.base import Completion, Message
from kgirl.harness.llm.ollama_backend import OllamaBackend
from kgirl.harness.llm.profiles import QWEN35, model_profile, ollama_backend, strip_think
from kgirl.harness.mind.budget import PRIORITY, Block, fit, refit
from kgirl.harness.mind.mind import current_episode, episode


# ---------------------------------------------------------------- 1 one window per model
class Profiles(unittest.TestCase):
    def test_router_asks_one_window_per_model(self):
        env = {"KGIRL_MIND_CTX": "24576", "KGIRL_LOCAL_ONLY": "1", "OLLAMA_HOST": "http://localhost:11434"}
        with mock.patch.dict(os.environ, env):
            for k in ("KGIRL_SMITH_MODEL", "KGIRL_BUILD_MODEL", "KGIRL_CHAT_MODEL", "KGIRL_JEV_MODEL"):
                os.environ.pop(k, None)
            r = Router.from_env()
        windows: dict[str, set] = {}
        for chain in r.chains.values():
            for b in chain:
                if isinstance(b, OllamaBackend):
                    windows.setdefault(b.model, set()).add(b.num_ctx)
        self.assertEqual(windows["qwen2.5-coder:7b"], {24576})      # smith, build and chat: one window
        self.assertTrue(all(len(w) == 1 for w in windows.values()), windows)

    def test_local_ignores_a_window_override_remote_honours_it(self):
        with mock.patch.dict(os.environ, {"KGIRL_MIND_CTX": "24576"}):
            self.assertEqual(ollama_backend("qwen2.5-coder:7b", num_ctx=4096).num_ctx, 24576)
            self.assertEqual(ollama_backend("qwen2.5-coder:7b", host="http://127.0.0.1:11435", num_ctx=4096).num_ctx,
                             4096)
            self.assertEqual(ollama_backend("qwen2.5-coder:7b:latest".replace(":7b:latest", ":7b")).num_ctx, 24576)
        self.assertTrue(model_profile(QWEN35).thinks)
        self.assertEqual(model_profile("deepseek-r1-distill-7b:latest").num_ctx, 16384)

    def test_strip_think(self):
        self.assertEqual(strip_think("<think>a\nb</think>\nanswer"), "answer")
        self.assertEqual(strip_think("plain"), "plain")
        self.assertEqual(strip_think("<think>cut off mid-thought"), "")


# ---------------------------------------------------------------- 2 the GPU gate
class GpuGate(unittest.TestCase):
    def setUp(self):
        gpu.reset()
        self.addCleanup(gpu.reset)

    def run_many(self, host: str, n: int = 6) -> int:
        peak, lock = [0], threading.Lock()

        def slow(path, payload, timeout):
            with lock:
                peak[0] = max(peak[0], gpu.gpu_busy())
            time.sleep(0.05)
            return {"message": {"content": "ok"}}

        backends = [OllamaBackend("qwen2.5-coder:7b", host=host) for _ in range(n)]
        for b in backends:
            b._request = slow
        threads = [threading.Thread(target=b.complete, args=("s", [Message("user", "x")])) for b in backends]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return peak[0]

    def test_local_calls_never_exceed_the_slots(self):
        with mock.patch.dict(os.environ, {"OLLAMA_NUM_PARALLEL": "2"}):
            gpu.reset()
            self.assertLessEqual(self.run_many("http://localhost:11434"), 2)
            self.assertGreaterEqual(gpu.slots(), 2)
        self.assertEqual(gpu.gpu_busy(), 0)

    def test_the_pocket_is_not_gated(self):
        self.assertEqual(self.run_many("http://127.0.0.1:11435"), 0)

    def test_timeout(self):
        with gpu.gpu_slot():
            with self.assertRaises(TimeoutError):
                with gpu.gpu_slot(timeout=0.05):
                    pass

    def test_is_local_host(self):
        self.assertTrue(gpu.is_local_host("http://localhost:11434"))
        self.assertTrue(gpu.is_local_host("127.0.0.1"))
        self.assertFalse(gpu.is_local_host("http://127.0.0.1:11435"))
        self.assertFalse(gpu.is_local_host("http://192.168.1.1:11434"))


# ---------------------------------------------------------------- 3 stream usage, format, health
class FakeResp:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return iter(self.lines)

    def __exit__(self, *exc):
        return False


def chunk(**kw) -> bytes:
    return (json.dumps(kw) + "\n").encode()


class StreamAndFormat(unittest.TestCase):
    def setUp(self):
        gpu.reset()

    def backend(self, lines):
        b = OllamaBackend("qwen2.5-coder:7b", host="http://127.0.0.1:9")
        b._open_stream = lambda payload: FakeResp(lines)
        b._fails = 3
        return b

    def test_usage_from_the_final_chunk_and_marked_up(self):
        b = self.backend([chunk(message={"content": "he"}), chunk(message={"content": "llo"}),
                          chunk(done=True, prompt_eval_count=120, eval_count=7, done_reason="stop")])
        usage: dict = {}
        self.assertEqual("".join(b.stream("s", [Message("user", "hi")], usage=usage)), "hello")
        self.assertEqual(usage, {"input_tokens": 120, "output_tokens": 7, "done_reason": "stop"})
        self.assertEqual(b._fails, 0)
        self.assertTrue(b._ok)

    def test_router_passes_usage_and_skips_backends_without_it(self):
        b = self.backend([chunk(message={"content": "x"}), chunk(done=True, prompt_eval_count=5, eval_count=2)])
        b.available = lambda: True
        r = Router({CHAT: [b]})
        usage: dict = {}
        self.assertEqual("".join(r.stream(CHAT, "s", [Message("user", "q")], usage=usage)), "x")
        self.assertEqual((usage["input_tokens"], usage["output_tokens"], usage["model"]), (5, 2, "qwen2.5-coder:7b"))
        self.assertEqual(r.usage[CHAT].input_tokens, 5)

        class Old:                                    # a backend (or test fake) that knows nothing of `usage`
            name, model = "old", "m"

            def available(self):
                return True

            def stream(self, system, messages, max_tokens=1024, temperature=0.2, stop=None):
                yield "y"

        u2: dict = {}
        self.assertEqual("".join(Router({CHAT: [Old()]}).stream(CHAT, "s", [], usage=u2)), "y")
        self.assertEqual(u2["output_tokens"], 0)

    def test_format_reaches_the_payload_only_when_asked(self):
        sent = []
        b = OllamaBackend("qwen2.5-coder:7b", host="http://127.0.0.1:9")
        b.available = lambda: True
        b._request = lambda path, payload, timeout: sent.append(payload) or {"message": {"content": "{}"}}
        schema = {"type": "object", "properties": {"a": {"type": "string"}}}
        Router({CHAT: [b]}).complete(CHAT, "s", [Message("user", "q")], format=schema)
        Router({CHAT: [b]}).complete(CHAT, "s", [Message("user", "q")])
        self.assertEqual(sent[0]["format"], schema)
        self.assertNotIn("format", sent[1])

        class Old:
            name, model = "old", "m"

            def available(self):
                return True

            def complete(self, system, messages, max_tokens=1024, temperature=0.2, stop=None):
                return Completion("ok", "m", "old")

        self.assertEqual(Router({CHAT: [Old()]}).complete(CHAT, "s", [], format=schema).text, "ok")

    def test_health_state_survives_threads(self):
        b = OllamaBackend("m", host="http://127.0.0.1:9")
        errs = []

        def hammer():
            try:
                for _ in range(500):
                    b._mark_down()
                    b._mark_up()
            except Exception as exc:  # noqa: BLE001
                errs.append(exc)

        ts = [threading.Thread(target=hammer) for _ in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(errs, [])
        self.assertEqual((b._ok, b._fails), (True, 0))


# ---------------------------------------------------------------- 4 bus episodes
class Episodes(unittest.TestCase):
    def test_start_stream_end_share_a_correlation_id(self):
        bus = Bus()
        seen = []
        bus.subscribe("*", seen.append)
        with episode(bus, "chat", 7, "chat", "qwen2.5-coder:7b") as info:
            start = current_episode()
            bus.publish("llm.stream.end", {"input_tokens": 10, "output_tokens": 3}, "mind", parent=start)
            with episode(bus, "build", 7):           # nested: covered by the outer episode
                pass
            info["steps"] = 2
        topics = [e.topic for e in seen]
        self.assertEqual(topics, ["mind.chat.start", "llm.stream.end", "mind.chat.end"])
        self.assertEqual(len({e.correlation_id or e.id for e in seen}), 1)
        end = seen[-1].payload
        self.assertEqual((end["kind"], end["ok"], end["steps"], end["conv"]), ("chat", True, 2, 7))
        self.assertIsNone(current_episode())

    def test_a_failed_run_ends_not_ok(self):
        bus = Bus()
        seen = []
        bus.subscribe("mind.chat.end", seen.append)
        with self.assertRaises(RuntimeError):
            with episode(bus, "task"):
                raise RuntimeError("boom")
        self.assertFalse(seen[0].payload["ok"])

    def test_mind_chat_publishes_its_episode_with_tokens(self):
        from kgirl.harness.assistant import Assistant
        from kgirl.harness.mind import Mind

        class Streamer:
            name, model = "ollama", "qwen2.5-coder:7b"

            def available(self):
                return True

            def stream(self, system, messages, max_tokens=1024, temperature=0.2, stop=None, usage=None):
                yield "the answer"
                if usage is not None:
                    usage.update(input_tokens=321, output_tokens=4, done_reason="stop")

            def complete(self, *a, **k):
                return Completion("the answer", self.model, self.name)

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KGIRL_VERIFY_ALLOWLIST": ""}):
            router = Router({CHAT: [Streamer()], BUILD: [], SCOUT: [], SMITH: [], JEV: []})
            a = Assistant(home=Path(d) / "home", router=router, trace=False, life=False)
            seen = []
            a.bus.subscribe("mind.*", seen.append)
            a.bus.subscribe("llm.stream.end", seen.append)
            mind = Mind(a, background_reflection=False, reflect_every=99)
            try:
                mind.chat(mind.start(), "hello there")
            finally:
                mind.store.close()
                a.close()
        topics = [e.topic for e in seen]
        self.assertEqual(topics, ["mind.chat.start", "llm.stream.end", "mind.chat.end"])
        self.assertEqual(seen[1].payload["input_tokens"], 321)
        self.assertEqual(len({e.correlation_id or e.id for e in seen}), 1)


class FormatThroughTheBus(unittest.TestCase):
    def test_a_schema_reaches_the_backend_from_mind_llm_text(self):
        import inspect
        from kgirl.harness.assistant import Assistant
        from kgirl.harness.mind import Mind
        got = []

        class Json:
            name, model = "ollama", "qwen2.5-coder:7b"

            def available(self):
                return True

            def complete(self, system, messages, max_tokens=1024, temperature=0.2, stop=None, format=None):
                got.append(format)
                return Completion("{}", self.model, self.name)

        schema = {"type": "object", "properties": {"facts": {"type": "array"}}}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"KGIRL_VERIFY_ALLOWLIST": ""}):
            router = Router({CHAT: [Json()], BUILD: [], SCOUT: [], SMITH: [], JEV: []})
            a = Assistant(home=Path(d) / "home", router=router, trace=False, life=False)
            mind = Mind(a, background_reflection=False, reflect_every=99)
            try:
                self.assertIn("format", inspect.signature(mind._llm_text).parameters)   # what Reflector probes
                mind._llm_text("s", "p", 100, 0.1, format=schema)
                mind._llm_text("s", "p", 100, 0.1)
            finally:
                mind.store.close()
                a.close()
        self.assertEqual(got, [schema, None])


# ---------------------------------------------------------------- 5 heavy lock handed back
class HeavyHandover(unittest.TestCase):
    def test_second_heavy_job_runs_while_the_first_waits_on_a_person(self):
        from kgirl.harness.console.core import Hub, JobManager
        jobs = JobManager(Hub())
        approved, second_done = threading.Event(), threading.Event()
        order = []

        def first(emit):
            order.append("first starts")
            with jobs.released_heavy():
                approved.wait(5)
            order.append("first ends")
            return "first"

        def second(emit):
            order.append("second runs")
            second_done.set()
            return "second"

        j1 = jobs.start("chat", "one", first, heavy=True)
        time.sleep(0.1)
        j2 = jobs.start("build", "two", second, heavy=True)
        self.assertTrue(second_done.wait(3), "the second heavy job was blocked by an approval wait")
        approved.set()
        for _ in range(60):
            if j1.status != "running" and j2.status != "running":
                break
            time.sleep(0.05)
        self.assertEqual((j1.status, j2.status), ("done", "done"))
        self.assertEqual(order, ["first starts", "second runs", "first ends"])
        self.assertFalse(jobs.heavy.locked())

    def test_released_heavy_is_a_no_op_off_a_heavy_thread(self):
        from kgirl.harness.console.core import Hub, JobManager
        jobs = JobManager(Hub())
        with jobs.released_heavy():
            pass
        self.assertFalse(jobs.heavy.locked())


# ---------------------------------------------------------------- 6 console server fixes
class ServerFixes(unittest.TestCase):
    def handler(self):
        from kgirl.harness.console.server import Handler
        h = object.__new__(Handler)
        starts = []

        class Jobs:
            def start(self, kind, label, fn, heavy=False):
                starts.append((kind, heavy, fn))
                return type("J", (), {"id": "j1"})()

        class A:
            home = Path(tempfile.gettempdir())
            bus = Bus()

        h.console = type("C", (), {"jobs": Jobs(), "a": A()})()
        return h, starts

    def test_matrix_query_gets_the_query_prefix_and_no_heavy_lock(self):
        from kgirl.harness.atlas import vectors
        h, starts = self.handler()
        seen = []

        class FakeMatrix:
            count = 1

            def __init__(self, path):
                pass

            def encode_query(self, vec):
                return b"", b""

            def search(self, bits, vals, k, shortlist):
                return []

        with tempfile.NamedTemporaryFile() as f, mock.patch.dict(os.environ, {"KGIRL_MATRIX": f.name}), \
                mock.patch.object(vectors, "Matrix", FakeMatrix), \
                mock.patch.object(vectors, "ollama_embedder", lambda cpu=True: (lambda texts: seen.extend(texts) or [[0.0]])):
            h._matrix_search_job("where is the router", 5)
            kind, heavy, fn = starts[0]
            fn(lambda *a, **k: None)
        self.assertEqual((kind, heavy), ("matrix", False))
        self.assertEqual(seen, [vectors.QUERY_PREFIX + "where is the router"])

    def test_cpu_only_jobs_skip_the_heavy_lock_and_ask_is_slow(self):
        from kgirl.harness.console import server
        h, starts = self.handler()
        h._holo_build_job({})
        h._holo_query_job({"query": "x"})
        self.assertEqual([(k, heavy) for k, heavy, _ in starts], [("holo-build", False), ("holo-query", False)])
        self.assertIn("kgirl_ask", server.SLOW_MCP)
        src = Path(server.__file__).read_text(encoding="utf-8")
        self.assertIn('c.jobs.start("index", spec, run, heavy=False)', src)


# ---------------------------------------------------------------- 7 mid-turn refit
class Refit(unittest.TestCase):
    def blocks(self):
        return [Block("persona", ["P" * 400], fixed=True),
                Block("rules", ["RULE: never push to main"], fixed=True),
                Block("memory", [f"memory item {i} " + "m" * 400 for i in range(10)], "MEMORY:", PRIORITY["memory"]),
                Block("now", ["the question"], fixed=True),
                Block("history", ["older turn " + "h" * 800 for _ in range(4)], priority=PRIORITY["history"],
                      clip=False),
                Block("tool_room", [], fixed=True, reserve=1500)]

    def test_rules_survive_and_tool_results_are_clipped_oldest_first(self):
        first = fit(self.blocks(), 3000)
        results = ["TOOL RESULT old " + "a" * 16000, "TOOL RESULT newer " + "b" * 16000, "TOOL RESULT newest " + "c" * 2000]
        new, clipped = refit(first, results, 3000)
        self.assertIn("RULE: never push to main", new.text("rules"))
        self.assertEqual(new.kept["memory"], [])                    # memory gave way first
        self.assertLess(len(clipped[0]), len(results[0]))            # the oldest result was clipped
        self.assertEqual(clipped[-1], results[-1])                   # the newest is whole
        self.assertLessEqual(new.used + sum(len(r) // 4 for r in clipped), 3000 + 50)

    def test_nothing_changes_when_it_fits(self):
        first = fit(self.blocks(), 20000)
        new, clipped = refit(first, ["TOOL RESULT small"], 20000)
        self.assertEqual(clipped, ["TOOL RESULT small"])
        self.assertEqual(new.kept["memory"], first.kept["memory"])


# ---------------------------------------------------------------- 8 CLI wiring
class CliWiring(unittest.TestCase):
    def test_promote_hook_is_optional_until_the_jev_lane_lands(self):
        from kgirl.harness import cli
        from kgirl.harness.jev import swarm
        res = type("R", (), {"applied": ["x.py"]})()
        if hasattr(swarm, "promote_trajectories"):
            self.skipTest("the Jev lane's promote_trajectories is present")
        self.assertEqual(cli._promote_trajectories(res, soup=None), [])

    def test_soup_embed_subcommand_exists(self):
        from kgirl.harness import cli
        src = Path(cli.__file__).read_text(encoding="utf-8")
        self.assertIn('ss.add_parser("embed"', src)
        self.assertIn("backfill_vectors", src)


if __name__ == "__main__":
    unittest.main()
