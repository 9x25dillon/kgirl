"""Wave 0 of ~/kgirl-teach/upgrade/PLAN.md: the four hazards confirmed in the 2026-11-20 audit check.

1. `kgirl build` imported `..atlas.secrets` (no such package) and crashed before doing anything.
2. One failed Ollama request turned the backend off for the rest of the session.
3. `/apply` in `kgirl ui` ran on the UI loop and waited for an approval dialog that loop had to open.
4. ConversationStore read its shared SQLite connection from several threads without the lock.

No model, network or GPU: the backend's HTTP call and clock are swapped for fakes.
"""

import importlib.util
import socket
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import tests.harness.wave0  # noqa: F401  (sys.path)
from kgirl.harness.llm.base import BackendError, Message
from kgirl.harness.llm.ollama_backend import BACKOFF_FIRST, BACKOFF_MAX, OllamaBackend
from kgirl.harness.mind.conversations import ConversationStore


class _Stop(Exception):
    pass


class BuildImports(unittest.TestCase):
    def test_build_gets_past_its_imports(self):
        from kgirl.harness import cli_mind

        class Mind:
            def scope(self):
                return "*"

            def builder(self, **kw):
                raise _Stop                      # reached only if the imports at the top of _build worked

        with tempfile.TemporaryDirectory() as d:
            spec = Path(d) / "spec.md"
            spec.write_text("add two numbers", encoding="utf-8")
            args = SimpleNamespace(spec=str(spec), n=1, k=1, allow_io=False)
            with self.assertRaises(_Stop):
                cli_mind._build(Mind(), args)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


TAGS = {"models": [{"name": "qwen2.5-coder:7b"}]}


class OllamaBackoff(unittest.TestCase):
    def make(self, answers):
        """`answers`: what each request does in turn: a dict is returned, an exception is raised."""
        b = OllamaBackend("qwen2.5-coder:7b", host="http://127.0.0.1:9")
        b._clock = self.clock = Clock()
        self.paths = []

        def request(path, payload, timeout):
            self.paths.append(path)
            a = answers.pop(0)
            if isinstance(a, BaseException):
                raise a
            return a

        b._request = request
        return b

    def test_down_server_is_retried_after_the_backoff(self):
        b = self.make([urllib.error.URLError(ConnectionRefusedError()), TAGS])
        self.assertFalse(b.available())
        self.assertFalse(b.available())              # inside the backoff: not asked again
        self.assertEqual(len(self.paths), 1)
        self.clock.t += BACKOFF_FIRST + 0.1
        self.assertTrue(b.available())               # asked again, and it is back
        self.assertEqual(len(self.paths), 2)

    def test_backoff_doubles_and_caps(self):
        refused = urllib.error.URLError(ConnectionRefusedError())
        b = self.make([refused] * 10)
        waits = []
        for _ in range(6):
            self.assertFalse(b.available())
            waits.append(b._down_until - self.clock.t)
            self.clock.t = b._down_until + 0.01
        self.assertEqual(waits[:3], [BACKOFF_FIRST, BACKOFF_FIRST * 2, BACKOFF_FIRST * 4])
        self.assertEqual(waits[-1], BACKOFF_MAX)

    def test_a_slow_answer_does_not_mark_the_server_down(self):
        b = self.make([TAGS, urllib.error.URLError(socket.timeout("timed out")), TimeoutError("read")])
        self.assertTrue(b.available())
        for _ in range(2):
            with self.assertRaises(BackendError):
                b.complete("sys", [Message("user", "hi")])
            self.assertTrue(b.available())
        self.assertEqual(len(self.paths), 3)         # no re-probe was needed

    def test_a_refused_connection_marks_it_down_then_success_resets(self):
        b = self.make([TAGS, urllib.error.URLError(ConnectionRefusedError()), TAGS,
                       {"message": {"content": "ok"}, "done_reason": "stop"}])
        self.assertTrue(b.available())
        with self.assertRaises(BackendError):
            b.complete("sys", [Message("user", "hi")])
        self.assertFalse(b.available())
        self.clock.t += BACKOFF_FIRST + 0.1
        self.assertTrue(b.available())
        self.assertEqual(b.complete("sys", [Message("user", "hi")]).text, "ok")
        self.assertEqual(b._fails, 0)

    def test_missing_model_is_asked_again_later(self):
        b = self.make([{"models": []}, TAGS])
        self.assertFalse(b.available())
        self.clock.t += BACKOFF_FIRST + 0.1
        self.assertTrue(b.available())               # pulled in the meantime


class StoreThreads(unittest.TestCase):
    def test_readers_and_writers_share_the_store(self):
        with tempfile.TemporaryDirectory() as d:
            store = ConversationStore(Path(d) / "c.db")
            conv = store.new("threads")
            errors, written = [], [0]
            stop = time.monotonic() + 1.5
            count_lock = threading.Lock()

            def writer(n):
                try:
                    while time.monotonic() < stop:
                        store.append(conv, "user", f"writer {n} says hello about sqlite threads")
                        with count_lock:
                            written[0] += 1
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            def reader():
                try:
                    while time.monotonic() < stop:
                        store.get(conv)
                        store.latest()
                        store.list()
                        store.turns(conv)
                        store.search("sqlite threads")
                        store.count(conv)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
            threads += [threading.Thread(target=reader) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])
            self.assertGreater(written[0], 0)
            self.assertEqual(store.count(conv), written[0])
            store.close()


HAVE_TEXTUAL = importlib.util.find_spec("textual") is not None
if HAVE_TEXTUAL:
    import tests.harness.ui  # noqa: F401
    from tests.harness.ui.fakes import FakeBackend
    from kgirl.harness.ui.app import ApprovalScreen, KgirlUI


@unittest.skipUnless(HAVE_TEXTUAL, "textual is not installed")
class ApplyDoesNotFreezeTheUI(unittest.IsolatedAsyncioTestCase):
    async def test_apply_waits_for_an_approval_the_ui_can_still_show(self):
        backend = FakeBackend()
        answered = threading.Event()

        def apply(conv_id):                          # like the real workspace write: ask, then wait for the answer
            backend.calls.append(("apply", conv_id))
            backend.push("approval", id="w1", question="write x.py?", detail="+new")
            if not answered.wait(5):
                return "approval timed out"
            return "applied x.py"

        def approve(approval_id, yes):
            backend.calls.append(("approve", approval_id, yes))
            answered.set()
            return True

        backend.apply, backend.approve = apply, approve
        app = KgirlUI(backend, pump_interval=0.01)
        app.STATUS_EVERY = app.CODE_EVERY = 3600
        async with app.run_test(size=(150, 45)) as pilot:
            await pilot.pause(0.1)
            prompt = app.query_one("#prompt")
            prompt.focus()
            prompt.value = "/apply"
            await pilot.press("enter")
            for _ in range(40):                      # the dialog opens while apply is still waiting
                await pilot.pause(0.05)
                if isinstance(app.screen, ApprovalScreen):
                    break
            self.assertIsInstance(app.screen, ApprovalScreen)
            await pilot.press("y")
            for _ in range(40):
                await pilot.pause(0.05)
                if "applied x.py" in " ".join(s.text for s in app.query_one("#chatlog").lines):
                    break
            self.assertIn(("approve", "w1", True), backend.calls)
            self.assertIn("applied x.py", " ".join(s.text for s in app.query_one("#chatlog").lines))


if __name__ == "__main__":
    unittest.main()
