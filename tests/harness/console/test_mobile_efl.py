"""Regression tests for the 12 Dec console / mobile / EFL integration (rescued from an uncommitted checkout).

Each test pins one defect found when that work was reviewed on 17 Dec 2026:
  - the model's `nexus` tool could run a live `learn`, which changes Soup statuses;
  - Nexus looked for the Holo store at holo/holo.db (it is $KGIRL_HOME/holo.db), counted rows in tables
    that do not exist, and its Holo chain check could never fail;
  - `/helix` and `/holo` created empty stores just by asking for status;
  - tools/mobile/export_travel_pack.py read a field EFL checks do not have;
  - /api/mobile/ask called the model outside the console job queue (no heavy lock).
"""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import tests.harness.console  # noqa: F401  (sys.path)
from kgirl.harness.assistant import Assistant
from kgirl.harness.console.core import Console
from kgirl.harness.console.server import Handler, _mobile_wait
from kgirl.harness.hermes.router import BUILD, CHAT, JEV, SCOUT, SMITH, Router
from kgirl.harness.llm.scripted import ScriptedBackend
from kgirl.harness.mind.mind import Mind
from kgirl.harness.nexus import Nexus

ROOT = Path(__file__).resolve().parents[3]


def _router() -> Router:
    backend = ScriptedBackend(lambda system, messages: "ok")
    return Router({role: [backend] for role in (SCOUT, SMITH, JEV, CHAT, BUILD)})


class _Home(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="kgirl-mobile-efl-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        env = mock.patch.dict(os.environ, {"KGIRL_CHUNKS_DB": "", "KGIRL_MATRIX": "", "KGIRL_HOME": str(self.home)})
        env.start()
        self.addCleanup(env.stop)
        self.a = Assistant(home=self.home, router=_router(), trace=False, life=False)
        self.addCleanup(self.a.close)


class MindToolTests(_Home):
    def _desktop_mind(self) -> Mind:
        from kgirl.harness.mind.desktop import DesktopController

        apps = self.root / "apps"
        apps.mkdir(exist_ok=True)
        return Mind(self.a, background_reflection=False, desktop=DesktopController(cwd=self.root, app_dirs=[apps]))

    def test_models_nexus_efl_come_with_the_desktop_tools(self):
        # The no-workspace, no-desktop set is pinned by tests/harness/mind/test_mind.py; these join the desktop set.
        bare = set(Mind(self.a, background_reflection=False, desktop=None).tools())
        self.assertFalse({"models", "nexus", "efl"} & bare, sorted(bare))
        self.assertTrue({"models", "nexus", "efl"} <= set(self._desktop_mind().tools()))

    def test_model_nexus_tool_never_learns_live(self):
        mind = self._desktop_mind()
        seen = {}

        def fake_learn(self_nx, *, workspace=None, dry_run=False, **kw):
            seen["dry_run"] = dry_run
            return SimpleNamespace(render=lambda: "preview")

        with mock.patch.object(Nexus, "learn", fake_learn):
            mind.tools()["nexus"].run({"action": "learn", "dry_run": False})
        self.assertIs(seen["dry_run"], True)

    def test_efl_tool_runs_l0_checks(self):
        out = self._desktop_mind().tools()["efl"].run({"action": "verify"})
        self.assertIn("E01", out)


class NexusStoreTests(_Home):
    def test_store_counts_read_real_tables(self):
        from kgirl.harness.helix.store import StateStore

        with StateStore(self.home) as st:
            st.commit("alpha", "task", task_seed="one two three")
        stores = Nexus(self.a).status()["stores"]
        self.assertEqual(stores["helix"], {"present": True, "rows": 1})
        self.assertEqual(stores["holo"], {"present": False, "rows": 0})

    def test_learn_verify_gate_flags_a_broken_holo_chain(self):
        from kgirl.harness.holo.store import DB_NAME, HoloStore

        (self.home / DB_NAME).write_bytes(b"")       # the gate only runs when the store file exists
        broken = {"repo:x": {"ok": False}, "repo:y": {"ok": True}}
        with mock.patch.object(HoloStore, "verify", return_value=broken):
            report = Nexus(self.a).learn(dry_run=True)
        gate = next(g for g in report.gates if g.tier == "verify")
        self.assertEqual(gate.verdict, "FLAGGED")
        self.assertIs(gate.metrics["holo_chain_ok"], False)
        self.assertEqual(gate.metrics["holo_broken"], ["repo:x"])

    def test_learn_verify_gate_passes_clean(self):
        report = Nexus(self.a).learn(dry_run=True)
        gate = next(g for g in report.gates if g.tier == "verify")
        self.assertEqual(gate.verdict, "PREVIEW")
        self.assertEqual(gate.metrics["efl"]["passed"], gate.metrics["efl"]["total"])
        self.assertNotIn("ecse_safety_floor", gate.metrics)


class SlashStoreTests(_Home):
    def test_helix_and_holo_status_do_not_create_stores(self):
        from kgirl.harness.cli_mind import _slash

        mind = Mind(self.a, background_reflection=False, desktop=None)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            _slash(mind, 1, "helix", "", None)
            _slash(mind, 1, "holo", "", None)
        self.assertFalse((self.home / "helix.db").exists())
        self.assertFalse((self.home / "holo.db").exists())
        self.assertIn("none yet", buf.getvalue())
        self.assertIn("not built yet", buf.getvalue())


class TravelPackTests(_Home):
    def test_export_builds_and_writes(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("export_travel_pack", ROOT / "tools/mobile/export_travel_pack.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out = self.root / "pack.json"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(mod.main(["-o", str(out), "--home", str(self.home)]), 0)
        pack = json.loads(out.read_text())
        self.assertEqual(pack["schema"], "kgirl-travel-pack-v1")
        self.assertEqual(pack["efl"]["verified"], pack["efl"]["total"])
        self.assertTrue(all("claim" in c for c in pack["efl"]["checks"]))


class MobileAskTests(_Home):
    def setUp(self):
        super().setUp()
        self.console = Console(self.a)
        self.addCleanup(self.console.close)
        Handler.console = self.console
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def request(self, method, path, body=None, token=True):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {"X-Kgirl-Token": self.console.token} if token else {}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body)
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        out = json.loads(resp.read())
        conn.close()
        return resp.status, out

    @staticmethod
    def _answer(text="forty-two"):
        return SimpleNamespace(text=text, intent="explain", backend="scripted", citations=["a.py:1"],
                               context_tokens=7)

    def test_mobile_ask_goes_through_the_job_queue(self):
        with mock.patch.object(self.a, "ask", return_value=self._answer()), \
                mock.patch.object(Console, "ask_job", autospec=True, side_effect=Console.ask_job) as spy:
            status, out = self.request("POST", "/api/mobile/ask", {"prompt": "what is it?"})
        self.assertEqual(status, 200, out)
        spy.assert_called_once()
        self.assertEqual(out["decision"], "answer")
        self.assertEqual(out["answer"], "forty-two")
        self.assertEqual(out["citations"], ["a.py:1"])
        self.assertTrue(out["local_only"])
        self.assertIsNotNone(self.console.jobs.get(out["job"]))

    def test_slow_answer_returns_the_job_id(self):
        gate = threading.Event()

        def slow(*a, **kw):
            gate.wait(10)
            return self._answer("late but whole")

        with mock.patch.object(self.a, "ask", side_effect=slow):
            status, out = self.request("POST", "/api/mobile/ask", {"prompt": "slow?", "wait": 0})
            self.assertEqual(status, 200, out)
            self.assertEqual(out["decision"], "pending")
            gate.set()
            deadline = time.time() + 10
            while time.time() < deadline:
                _, job = self.request("GET", "/api/jobs/" + out["job"])
                if job["status"] != "running":
                    break
                time.sleep(0.05)
        self.assertEqual(job["status"], "done")

    def test_mobile_endpoints_need_the_token(self):
        status, _ = self.request("GET", "/api/mobile/bootstrap", token=False)
        self.assertEqual(status, 403)
        status, _ = self.request("POST", "/api/mobile/ask", {"prompt": "x"}, token=False)
        self.assertEqual(status, 403)

    def test_wait_is_clamped(self):
        self.assertEqual(_mobile_wait(None), 600.0)
        self.assertEqual(_mobile_wait("nope"), 600.0)
        self.assertEqual(_mobile_wait(-5), 0.0)
        self.assertEqual(_mobile_wait(10_000), 600.0)
        self.assertEqual(_mobile_wait("2.5"), 2.5)


if __name__ == "__main__":
    unittest.main()
