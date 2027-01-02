"""Integration tests for the Daemon -> Console live event bridge (`DaemonServer` -> `DaemonEventBridge` -> `Hub` + `/api/daemon`).

Runs against a real `DaemonServer` bound to an isolated short Unix socket in `/tmp` and a real `Console`
in a separate `Assistant` instance, proving cross-service event streaming with zero network ports or LLMs.
"""

from __future__ import annotations

import http.client
import json
import os
import queue
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import tests.harness.console  # noqa: F401  (sys.path)
from kgirl.harness.agent_service.daemon import DaemonServer, _rpc_once
from kgirl.harness.assistant import Assistant
from kgirl.harness.console.core import Console
from kgirl.harness.console.server import Handler
from kgirl.harness.hermes.router import BUILD, CHAT, JEV, SCOUT, SMITH, Router


class DaemonConsoleBridgeTests(unittest.TestCase):
    def setUp(self):
        # Short /tmp directory so AF_UNIX path stays well below 100 bytes
        self.tmp = tempfile.TemporaryDirectory(prefix="kgd-")
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        env = mock.patch.dict(os.environ, {"KGIRL_CHUNKS_DB": "", "KGIRL_MATRIX": ""})
        env.start()
        self.addCleanup(env.stop)

        empty_router = Router({r: [] for r in (SCOUT, SMITH, JEV, CHAT, BUILD)})
        self.daemon_a = Assistant(home=root / "dhome", router=empty_router, trace=False, life=False)
        self.addCleanup(self.daemon_a.close)
        self.sock_path = root / "agent.sock"
        self.daemon = DaemonServer(self.daemon_a, sock_path=self.sock_path)
        self.daemon_thread = threading.Thread(target=self.daemon.serve_forever, daemon=True)
        self.daemon_thread.start()
        self.addCleanup(self.daemon.server_close)
        self.addCleanup(self.daemon.shutdown)

        self.console_a = Assistant(home=root / "chome", router=empty_router, trace=False, life=False)
        self.addCleanup(self.console_a.close)
        self.console = Console(
            self.console_a,
            enable_desktop=False,
            daemon_bridge=True,
            daemon_sock=self.sock_path,
            daemon_poll_s=0.03,
        )
        self.addCleanup(self.console.close)

    def test_mcp_tool_calls_stream_live_into_console_hub_and_api_daemon(self):
        q = self.console.hub.subscribe()
        self.addCleanup(lambda: self.console.hub.unsubscribe(q))

        # External CLI ("claude-code") connects to the Unix socket and calls kgirl_ls on a temp workspace
        ws = Path(self.tmp.name) / "proj"
        ws.mkdir()
        (ws / "hello.py").write_text("x = 1\n", encoding="utf-8")

        _rpc_once(
            self.sock_path,
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "claude-code"}}},
        )
        resp = _rpc_once(
            self.sock_path,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "kgirl_ls", "arguments": {"workspace": str(ws), "caller": "claude-code"}},
            },
        )
        self.assertFalse(resp["result"]["isError"])

        # Wait up to 2s for DaemonEventBridge to pump the daemon's bus envelopes into Console.hub
        bridged: list[dict] = []
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                ev = q.get(timeout=0.05)
                if ev.get("type") == "daemon" or ev.get("origin") == "daemon":
                    bridged.append(ev)
                    topics = {
                        (x.get("event") or {}).get("topic") or x.get("topic")
                        for x in bridged
                    }
                    if "daemon.mcp.call" in topics and "daemon.mcp.done" in topics:
                        break
            except queue.Empty:
                continue

        daemon_calls = [
            x["event"] for x in bridged
            if x.get("type") == "daemon" and x["event"].get("topic") == "daemon.mcp.call"
        ]
        self.assertTrue(daemon_calls, f"expected daemon.mcp.call in {bridged}")
        self.assertEqual(daemon_calls[0]["payload"]["tool"], "kgirl_ls")
        self.assertEqual(daemon_calls[0]["payload"]["caller"], "claude-code")

        # Also verify HTTP /api/daemon endpoint exposes live status + buffered events
        Handler.console = self.console
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
        conn.request("GET", "/api/daemon", headers={"X-Kgirl-Token": self.console.token})
        http_resp = conn.getresponse()
        body = json.loads(http_resp.read())
        conn.close()

        self.assertEqual(http_resp.status, 200)
        self.assertTrue(body["running"])
        self.assertTrue(body["bridge_enabled"])
        self.assertGreaterEqual(body["event_seq"], 2)
        self.assertTrue(any(e["topic"] == "daemon.mcp.done" for e in body["events"]))


    def test_attach_seeds_cursor_and_skips_pre_attach_history(self):
        ws = Path(self.tmp.name) / "hist"
        ws.mkdir()
        (ws / "a.py").write_text("x = 1\n", encoding="utf-8")
        _rpc_once(self.sock_path, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                   "params": {"clientInfo": {"name": "claude-code"}}})
        _rpc_once(self.sock_path, {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                   "params": {"name": "kgirl_ls", "arguments": {"workspace": str(ws), "caller": "claude-code"}}})
        st = _rpc_once(self.sock_path, {"jsonrpc": "2.0", "id": 3, "method": "daemon/status", "params": {}})["result"]
        history_seq = int(st["event_seq"])
        self.assertGreaterEqual(history_seq, 2)

        root = Path(self.tmp.name)
        empty_router = Router({r: [] for r in (SCOUT, SMITH, JEV, CHAT, BUILD)})
        late_a = Assistant(home=root / "late", router=empty_router, trace=False, life=False)
        self.addCleanup(late_a.close)
        late = Console(late_a, enable_desktop=False, daemon_bridge=True,
                       daemon_sock=self.sock_path, daemon_poll_s=0.03)
        self.addCleanup(late.close)
        self.assertEqual(late.daemon_bridge.last_seq, history_seq)

        q = late.hub.subscribe()
        self.addCleanup(lambda: late.hub.unsubscribe(q))
        _rpc_once(self.sock_path, {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                                   "params": {"name": "kgirl_ls", "arguments": {"workspace": str(ws), "caller": "claude-code"}}})
        bridged: list[dict] = []
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            try:
                ev = q.get(timeout=0.05)
            except queue.Empty:
                continue
            if ev.get("type") == "daemon":
                bridged.append(ev["event"])
                if any(e.get("topic") == "daemon.mcp.done" for e in bridged):
                    break
        self.assertTrue(bridged, "expected post-attach events to stream")
        self.assertTrue(all(int(e["seq"]) > history_seq for e in bridged))
        self.assertTrue(any(e.get("topic") == "daemon.mcp.call" for e in bridged))


if __name__ == "__main__":
    unittest.main()
