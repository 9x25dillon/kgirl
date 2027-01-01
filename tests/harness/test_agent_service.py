"""Offline unit tests for kgirl's autonomous coding agent service, policy, journal, and Unix-socket daemon."""

from __future__ import annotations

import io
import json
import os
import socket
import sqlite3
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import tests.harness._fixtures  # noqa: F401
from kgirl.harness.agent_service import (
    CodingService,
    CommandPolicy,
    DaemonServer,
    check_porter_write,
    daemon_ping,
    daemon_status,
    serve_stdio_proxy,
    validate_workspace_root,
)
from kgirl.harness.assistant import Assistant
from kgirl.harness.hermes import Router
from kgirl.harness.llm import ScriptedBackend
from kgirl.harness.mcp_server import MCPServer


def _make_porter_db(path: Path, *, project: str, session_id: str, claim_path: str, protect_paths: list[str] | None = None) -> None:
    conn = sqlite3.connect(str(path))
    conn.executescript(
        """
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY, agent TEXT NOT NULL, project TEXT NOT NULL, task TEXT NOT NULL,
            host TEXT, pid INTEGER, started TEXT NOT NULL, last_seen TEXT NOT NULL,
            ended TEXT, summary TEXT, cursor INTEGER NOT NULL DEFAULT 0,
            seen_directive INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE directives (
            id INTEGER PRIMARY KEY, project TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
            paths TEXT NOT NULL DEFAULT '[]', rank INTEGER NOT NULL DEFAULT 100,
            via TEXT NOT NULL, created TEXT NOT NULL, retired TEXT);
        CREATE TABLE claims (
            session TEXT NOT NULL, project TEXT NOT NULL, path TEXT NOT NULL, intent TEXT NOT NULL,
            created TEXT NOT NULL, PRIMARY KEY (session, path));
        """
    )
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    conn.execute(
        "INSERT INTO sessions(id, agent, project, task, host, pid, started, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (session_id, "claude-code", project, "other work", socket.gethostname(), os.getpid(), now, now),
    )
    conn.execute(
        "INSERT INTO claims(session, project, path, intent, created) VALUES (?, ?, ?, ?, ?)",
        (session_id, project, claim_path, "editing", now),
    )
    if protect_paths:
        conn.execute(
            "INSERT INTO directives(project, kind, text, paths, via, created) VALUES (?, 'protect', ?, ?, 'user', ?)",
            (project, "do not touch protected files", json.dumps(protect_paths), now),
        )
    conn.commit()
    conn.close()


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ws = Path(self.tmp.name) / "proj"
        self.ws.mkdir()
        (self.ws / "run_check.py").write_text("print('ok')\n", encoding="utf-8")

    def test_workspace_root_rejects_system_home_and_root(self):
        self.assertEqual(validate_workspace_root(self.ws, write=True), self.ws.resolve())
        with self.assertRaises(PermissionError):
            validate_workspace_root("/", write=False)
        with self.assertRaises(PermissionError):
            validate_workspace_root(Path.home(), write=False)
        with self.assertRaises(PermissionError):
            validate_workspace_root("/etc", write=False)

    def test_command_policy_safe_exec_allows_dev_and_blocks_dangerous(self):
        pol = CommandPolicy(allow_safe_exec=True)
        for ok_cmd in (
            "pytest -q",
            "python3 -m pytest -q",
            "python3 -m unittest discover -q",
            "python3 run_check.py",
            "PYTHONPATH=src python3 -m py_compile run_check.py",
            "git status -sb",
            "git diff --stat",
            "git log --oneline -5",
            "npm test",
            "cargo test",
            "go test ./...",
            "rg TODO .",
        ):
            argv, _ = pol.parse_and_check(ok_cmd, self.ws)
            self.assertTrue(argv, ok_cmd)

        for bad_cmd in (
            "rm -rf .",
            "sudo ls",
            "curl https://example.com",
            "git push origin main",
            "git commit -m hi",
            "git reset --hard HEAD",
            "python3 -c 'import os; os.system(\"id\")'",
            "pytest -q; rm -rf /tmp/x",
            "pytest -q | cat",
            "cat $(echo /etc/passwd)",
            "cat .env",
            "cat ~/.ssh/id_rsa",
            "find . -delete",
            "npm install evil",
        ):
            with self.assertRaises(PermissionError, msg=bad_cmd):
                pol.parse_and_check(bad_cmd, self.ws)

    def test_porter_claim_and_protect_directive_blocking(self):
        db = Path(self.tmp.name) / "porter.sqlite"
        _make_porter_db(
            db,
            project=str(self.ws.resolve()),
            session_id="claude-code-beef",
            claim_path="src/locked.py",
            protect_paths=["secrets/*.py"],
        )
        with mock.patch.dict(os.environ, {"AURIC_PORTER_DB": str(db), "KGIRL_IGNORE_PORTER": "0"}):
            # Another session's claim blocks writes
            err = check_porter_write(self.ws, "src/locked.py")
            self.assertIsNotNone(err)
            self.assertNotIn("claude-code-beef", err)  # holder id is the bypass token; never leak it
            # Passing the owner's own session ID succeeds
            self.assertIsNone(check_porter_write(self.ws, "src/locked.py", caller_session="claude-code-beef"))
            # Unclaimed sibling path succeeds
            self.assertIsNone(check_porter_write(self.ws, "src/other.py"))
            # Protect directive blocks even the owning session
            perr = check_porter_write(self.ws, "secrets/prod.py", caller_session="claude-code-beef")
            self.assertIsNotNone(perr)
            self.assertIn("protect", perr)


    def test_undo_refuses_paths_claimed_by_another_live_session(self):
        from kgirl.harness.agent_service.workspaces import JournalStore, WorkspaceRegistry
        from kgirl.harness.agent_service.policy import CommandPolicy
        db = Path(self.tmp.name) / "porter2.sqlite"
        _make_porter_db(db, project=str(self.ws.resolve()), session_id="claude-code-beef", claim_path="src/locked.py")
        journal = JournalStore(Path(self.tmp.name) / "journal.db")
        self.addCleanup(journal.close)
        reg = WorkspaceRegistry(journal, CommandPolicy())
        (self.ws / "src").mkdir()
        (self.ws / "src" / "locked.py").write_text("x = 1\n")
        gw = reg.workspace(self.ws, write=True)
        gw.edit("src/locked.py", "x = 1", "x = 2")
        with mock.patch.dict(os.environ, {"AURIC_PORTER_DB": str(db), "KGIRL_IGNORE_PORTER": "0"}):
            msg = reg.undo_workspace(self.ws)
        self.assertIn("STOPPED", msg)
        self.assertNotIn("claude-code-beef", msg)
        self.assertEqual((self.ws / "src" / "locked.py").read_text(), "x = 2\n")


class WorkspaceGatewayAndAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name) / "home"
        self.ws = Path(self.tmp.name) / "proj"
        self.ws.mkdir()
        (self.ws / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
        (self.ws / "test_calc.py").write_text(
            "import unittest\nfrom calc import add\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(2, 3), 5)\n",
            encoding="utf-8",
        )
        self.env = mock.patch.dict(
            os.environ,
            {
                "KGIRL_MCP_AGENT": "1",
                "KGIRL_AGENT_SAFE_EXEC": "1",
                "KGIRL_IGNORE_PORTER": "1",
            },
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def _assistant(self, chat_replies=None):
        backend = ScriptedBackend(chat_replies or ["done"])
        router = Router({"scout": [backend], "smith": [backend], "jev": [backend], "chat": [backend], "build": [backend]})
        a = Assistant(home=self.home, router=router, trace=False, life=False)
        self.addCleanup(a.close)
        return a

    def test_direct_workspace_tools_patch_write_run_diff_undo(self):
        a = self._assistant()
        srv = MCPServer(a)
        self.addCleanup(srv.close)

        def call_tool(name, args):
            resp = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": args}})
            return resp["result"]

        # Read, ls, grep
        ls_res = call_tool("kgirl_ls", {"workspace": str(self.ws)})
        self.assertFalse(ls_res["isError"])
        self.assertIn("calc.py", ls_res["content"][0]["text"])

        rd = call_tool("kgirl_read", {"workspace": str(self.ws), "path": "calc.py"})
        self.assertFalse(rd["isError"])
        self.assertIn("return a - b", rd["content"][0]["text"])

        gr = call_tool("kgirl_grep", {"workspace": str(self.ws), "pattern": "def add"})
        self.assertFalse(gr["isError"])
        self.assertIn("calc.py:1:", gr["content"][0]["text"])

        # Patch directly + verify + diff + undo
        pat = call_tool(
            "kgirl_patch",
            {"workspace": str(self.ws), "path": "calc.py", "search": "return a - b", "replace": "return a + b"},
        )
        self.assertFalse(pat["isError"], pat)
        self.assertIn("+    return a + b", pat["content"][0]["text"])
        self.assertIn("return a + b", (self.ws / "calc.py").read_text(encoding="utf-8"))

        run_res = call_tool("kgirl_run", {"workspace": str(self.ws), "command": "python3 -m unittest test_calc.py"})
        self.assertFalse(run_res["isError"], run_res)
        self.assertIn("exit=0", run_res["content"][0]["text"])

        diff_res = call_tool("kgirl_diff", {"workspace": str(self.ws)})
        self.assertIn("-    return a - b", diff_res["content"][0]["text"])

        undo_res = call_tool("kgirl_undo", {"workspace": str(self.ws), "steps": 1})
        self.assertFalse(undo_res["isError"])
        self.assertIn("return a - b", (self.ws / "calc.py").read_text(encoding="utf-8"))

    def test_dry_run_stage_and_apply_with_conflict_detection(self):
        a = self._assistant()
        svc = CodingService(a, allow_agent=True)
        self.addCleanup(svc.close)

        staged = svc.patch(str(self.ws), "calc.py", "return a - b", "return a + b", dry_run=True)
        self.assertIn("staged patch p_", staged)
        # File is still unchanged on disk
        self.assertIn("return a - b", (self.ws / "calc.py").read_text(encoding="utf-8"))
        patch_id = staged.split("staged patch ", 1)[1].split(" ", 1)[0]

        # Apply succeeds cleanly
        applied = svc.apply(patch_id)
        self.assertIn("applied patch", applied)
        self.assertIn("return a + b", (self.ws / "calc.py").read_text(encoding="utf-8"))

        # Stage another patch, then modify the file externally -> apply reports conflict
        staged2 = svc.patch(str(self.ws), "calc.py", "return a + b", "return a * b", dry_run=True)
        patch_id2 = staged2.split("staged patch ", 1)[1].split(" ", 1)[0]
        (self.ws / "calc.py").write_text("def add(a, b):\n    return 42\n", encoding="utf-8")
        conflict = svc.apply(patch_id2)
        self.assertIn("NOT applied due to conflicts", conflict)

    def test_fail_closed_when_mcp_agent_flag_unset(self):
        a = self._assistant()
        srv = MCPServer(a)
        self.addCleanup(srv.close)
        with mock.patch.dict(os.environ, {"KGIRL_MCP_AGENT": "0"}):
            # Read-only still works
            rd = srv.handle(
                {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                 "params": {"name": "kgirl_read", "arguments": {"workspace": str(self.ws), "path": "calc.py"}}}
            )["result"]
            self.assertFalse(rd["isError"])
            # Direct write is refused
            wr = srv.handle(
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                 "params": {"name": "kgirl_write",
                            "arguments": {"workspace": str(self.ws), "path": "x.py", "content": "x = 1\n"}}}
            )["result"]
            self.assertTrue(wr["isError"])
            self.assertIn("KGIRL_MCP_AGENT=1", wr["content"][0]["text"])

    def test_autonomous_kgirl_code_direct_and_staged(self):
        replies = [
            '<tool>read_file {"path": "calc.py"}</tool>',
            '<tool>edit {"path": "calc.py", "search": "return a - b", "replace": "return a + b"}</tool>',
            "Fixed add() in calc.py to add instead of subtract.",
        ]
        a = self._assistant(replies)
        svc = CodingService(a, allow_agent=True)
        self.addCleanup(svc.close)

        # Direct mode
        out = svc.code(
            "Fix add() in calc.py",
            str(self.ws),
            files=["calc.py"],
            verify="python3 -m unittest test_calc.py",
            apply=True,
            caller="antigravity",
        )
        self.assertIn("kgirl_code [applied]", out)
        self.assertIn("exit=0", out)
        self.assertIn("RISK FLAGS: none", out)              # an honest one-line fix raises no flag
        self.assertIn("return a + b", (self.ws / "calc.py").read_text(encoding="utf-8"))

        # Undo restores original before staged test
        svc.undo(str(self.ws), steps=1)
        self.assertIn("return a - b", (self.ws / "calc.py").read_text(encoding="utf-8"))

        # Staged sandbox mode leaves workspace untouched until kgirl_apply
        a2 = self._assistant(list(replies))
        svc2 = CodingService(a2, allow_agent=True)
        self.addCleanup(svc2.close)
        staged = svc2.code("Fix add() in calc.py", str(self.ws), apply=False, caller="codex")
        self.assertIn("kgirl_code [staged]", staged)
        self.assertIn("patch_id=p_", staged)
        self.assertIn("RISK FLAGS: none", staged)
        self.assertIn("return a - b", (self.ws / "calc.py").read_text(encoding="utf-8"))
        patch_id = staged.split("patch_id=", 1)[1].split()[0]
        svc2.apply(patch_id)
        self.assertIn("return a + b", (self.ws / "calc.py").read_text(encoding="utf-8"))


class SessionIdentitySliceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="kgd-")
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name) / "h"
        self.sock = Path(self.tmp.name) / "a.sock"

    def test_journal_migration_is_additive_and_idempotent(self):
        from kgirl.harness.agent_service.workspaces import JournalStore
        db = Path(self.tmp.name) / "j.db"
        j1 = JournalStore(db)
        cid = j1.record_change("/w", "a.py", None, "x\n", caller="legacy")
        j1.close()
        j2 = JournalStore(db)
        self.addCleanup(j2.close)
        row = j2._conn.execute("SELECT session_id, ws_fp, run_id FROM changes WHERE id=?", (cid,)).fetchone()
        self.assertEqual(tuple(row), (None, None, None))
        cols = {r[1] for r in j2._conn.execute("PRAGMA table_info(staged_patches)")}
        self.assertIn("applied_session_id", cols)

    def test_daemon_mints_sid_per_connection_and_strips_client_spoof(self):
        from kgirl.harness.agent_service.daemon import _rpc_once
        a = Assistant(home=self.home, router=Router({"scout": [], "smith": [], "jev": []}), trace=False, life=False)
        self.addCleanup(a.close)
        srv = DaemonServer(a, sock_path=self.sock)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            self.assertTrue(daemon_ping(self.sock))
            r1 = _rpc_once(self.sock, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                       "params": {"clientInfo": {"name": "c1"}}})
            sid1 = r1["result"]["_meta"]["session_id"]
            self.assertRegex(sid1, r"^s_[0-9a-f]{32}$")
            r2 = _rpc_once(self.sock, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                                       "params": {"clientInfo": {"name": "c2"}}})
            self.assertNotEqual(r2["result"]["_meta"]["session_id"], sid1)
            with mock.patch.object(srv.mcp, "handle", return_value={"jsonrpc": "2.0", "id": 9, "result": {}}) as h:
                srv.dispatch({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                              "params": {"name": "kgirl_ls", "arguments": {"workspace": "/tmp", "_session": "s_spoof"}}},
                             session_id=sid1)
                args = h.call_args[0][0]["params"]["arguments"]
                self.assertEqual(args["_session"], sid1)
            self.assertTrue(daemon_status(self.home, self.sock)["running"])
        finally:
            srv.shutdown()
            srv.server_close()


class DaemonProxyTests(unittest.TestCase):
    def setUp(self):
        # Short /tmp dir so AF_UNIX socket path stays well below 108 bytes.
        self.tmp = tempfile.TemporaryDirectory(prefix="kgd-")
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name) / "h"
        self.ws = Path(self.tmp.name) / "w"
        self.ws.mkdir()
        self.sock = Path(self.tmp.name) / "a.sock"
        self.env = mock.patch.dict(
            os.environ,
            {"KGIRL_MCP_AGENT": "1", "KGIRL_AGENT_SAFE_EXEC": "1", "KGIRL_IGNORE_PORTER": "1"},
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_daemon_roundtrip_client_attribution_and_notification(self):
        a = Assistant(home=self.home, router=Router({"scout": [], "smith": [], "jev": []}), trace=False, life=False)
        self.addCleanup(a.close)
        srv = DaemonServer(a, sock_path=self.sock)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            self.assertTrue(daemon_ping(self.sock))
            st = daemon_status(self.home, self.sock)
            self.assertTrue(st["running"])

            msgs = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                 "params": {"protocolVersion": "2025-06-18", "clientInfo": {"name": "claude-code", "version": "1.0"}}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                 "params": {"name": "kgirl_write",
                            "arguments": {"workspace": str(self.ws), "path": "hello.py", "content": "x = 1\n"}}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                 "params": {"name": "kgirl_service_status", "arguments": {"include_gpu": False}}},
            ]
            stdin = io.StringIO("\n".join(json.dumps(m) for m in msgs) + "\n")
            stdout = io.StringIO()
            serve_stdio_proxy(self.sock, stdin=stdin, stdout=stdout)

            replies = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
            self.assertEqual([r["id"] for r in replies], [1, 2, 3])
            self.assertFalse(replies[1]["result"]["isError"])
            self.assertEqual((self.ws / "hello.py").read_text(encoding="utf-8"), "x = 1\n")

            # Verify client attribution was recorded in the shared journal
            status_json = json.loads(replies[2]["result"]["content"][0]["text"])
            self.assertEqual(status_json["mode"], "daemon")
            self.assertEqual(status_json["recent_changes"][0]["caller"], "claude-code")
        finally:
            srv.shutdown()
            t.join(timeout=3.0)
            srv.server_close()

    def test_proxy_falls_back_to_standalone_when_socket_missing(self):
        a = Assistant(home=self.home, router=Router({"scout": [], "smith": [], "jev": []}), trace=False, life=False)
        self.addCleanup(a.close)
        missing_sock = Path(self.tmp.name) / "missing.sock"
        stdin = io.StringIO(json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}) + "\n")
        stdout = io.StringIO()
        created = []

        def factory():
            m = MCPServer(a)
            created.append(m)
            return m

        serve_stdio_proxy(missing_sock, stdin=stdin, stdout=stdout, fallback_factory=factory)
        self.assertEqual(len(created), 1)
        out = json.loads(stdout.getvalue().strip())
        self.assertEqual(out["id"], 9)
        self.assertEqual(out["result"], {})


if __name__ == "__main__":
    unittest.main()
