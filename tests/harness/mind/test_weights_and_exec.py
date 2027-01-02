"""Offline unit tests for multi-model/weight/quant routing, user-exec permissions, git/fs/sessions, and Mind tools."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests.harness._fixtures  # noqa: F401
from kgirl.harness.cli_mind import parse_model_slash
from kgirl.harness.hermes.router import CHAT, Router
from kgirl.harness.llm.scripted import ScriptedBackend
from kgirl.harness.llm.weights import WeightRegistry, discover_tauls_weights
from kgirl.harness.mind.desktop import DesktopController, refusal_reason
from kgirl.harness.mind.workspace import WorkspaceError
from tests.harness.mind import test_mind as base


def _seed_porter(db_path: Path, project: str) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY, agent TEXT NOT NULL, project TEXT NOT NULL, task TEXT NOT NULL,
            host TEXT, pid INTEGER, started TEXT NOT NULL, last_seen TEXT NOT NULL,
            ended TEXT, summary TEXT, cursor INTEGER NOT NULL DEFAULT 0,
            seen_directive INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE claims (
            session TEXT NOT NULL, project TEXT NOT NULL, path TEXT NOT NULL, intent TEXT NOT NULL,
            created TEXT NOT NULL, PRIMARY KEY (session, path)
        );
        CREATE TABLE events (
            id INTEGER PRIMARY KEY, project TEXT NOT NULL, actor TEXT NOT NULL, kind TEXT NOT NULL,
            message TEXT NOT NULL, paths TEXT NOT NULL DEFAULT '[]', recipient TEXT, ref INTEGER,
            created TEXT NOT NULL, delivered_to TEXT
        );
    """)
    conn.execute(
        "INSERT INTO sessions (id, agent, project, task, host, pid, started, last_seen) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("claude-code-demo", "claude-code", project, "Fix Unreal fjord rink", "host", 0,
         "2026-12-10T20:00:00+00:00", "2026-12-10T21:00:00+00:00"),
    )
    conn.execute(
        "INSERT INTO claims (session, project, path, intent, created) VALUES (?, ?, ?, ?, ?)",
        ("claude-code-demo", project, "games/ice-run-unreal/Source/IceRun/IceRink.cpp", "edit", "2026-12-10T20:30:00+00:00"),
    )
    conn.commit()
    conn.close()


class WeightRegistryAndRouterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.tauls_root = self.root / "tauls"
        gen = self.tauls_root / "lifecycle" / "generations" / "gen_0001"
        gen.mkdir(parents=True)
        (gen / "inference.pt").write_bytes(b"packed")
        (gen / "model.pt").write_bytes(b"dense")
        (gen / "tokenizer.json").write_text("{}", encoding="utf-8")
        (gen / "manifest.json").write_text(json.dumps({"quantization": {"selected_mode": "int8_outlier"}}), encoding="utf-8")
        (self.tauls_root / "lifecycle" / "active").symlink_to(gen)

    def test_discover_tauls_weights_reports_quant_and_dense(self):
        entries = discover_tauls_weights([self.tauls_root])
        ids = {e.id for e in entries}
        self.assertIn("tauls:active:int8_outlier", ids)
        self.assertIn("tauls:active:dense", ids)

    def test_router_switches_models_weights_quants_and_situations(self):
        reg = WeightRegistry(home=self.root / "home", tauls_roots=[self.tauls_root])
        router = Router({CHAT: [ScriptedBackend(["default"])]}, registry=reg)

        res_dense = router.use_model(weights="active", quant="dense", role=CHAT)
        self.assertEqual(res_dense["backend"], "tauls")
        self.assertEqual(res_dense["quant"], "dense")
        self.assertFalse(router.chains[CHAT][0].prefer_inference)

        res_int4 = router.use_situation("tauls-int4", role=CHAT)
        self.assertEqual(res_int4["backend"], "tauls")
        self.assertEqual(res_int4["quant"], "int4_outlier")
        self.assertEqual(router.active_situations[CHAT], "tauls-int4")

        reg.save_situation("my-fast", model="qwen2.5-coder:1.5b", quant="Q4_K_M")
        self.assertIn("my-fast", reg.situations())

        router.reset_roles(CHAT)
        self.assertEqual(len(router.chains[CHAT]), 1)
        self.assertEqual(router.chains[CHAT][0].name, "scripted")

    def test_parse_model_slash_variants(self):
        self.assertEqual(parse_model_slash("model", ""), {"action": "list"})
        self.assertEqual(parse_model_slash("weights", "active int4_outlier"),
                         {"action": "use", "weights": "active", "quant": "int4_outlier"})
        self.assertEqual(parse_model_slash("situation", "reason"),
                         {"action": "situation", "situation": "reason"})
        self.assertEqual(parse_model_slash("quant", "dense"),
                         {"action": "use", "quant": "dense", "weights": "active"})


class UserExecAndSessionsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sub = self.root / "repo"
        self.sub.mkdir()
        (self.sub / "hello.py").write_text("x = 1\n", encoding="utf-8")

    def test_full_exec_permits_user_commands_and_shell_chains_but_keeps_secret_shield(self):
        self.assertIsNotNone(refusal_reason(["git", "commit", "-m", "hi"], "git commit -m hi", full_exec=False))
        self.assertIsNone(refusal_reason(["git", "commit", "-m", "hi"], "git commit -m hi", full_exec=True))
        self.assertIsNotNone(refusal_reason(["cat", "~/.ssh/id_rsa"], "cat ~/.ssh/id_rsa", full_exec=True))

        dk = DesktopController(cwd=self.root, auto_approve=True, full_exec=True)
        done = subprocess.CompletedProcess(args=[], returncode=0, stdout="ok\n", stderr="")
        with mock.patch("subprocess.run", return_value=done) as run_mock:
            out = dk.host_run("echo a && echo b", cwd=str(self.sub))
        self.assertIn("ok", out)
        self.assertEqual(run_mock.call_args.kwargs["cwd"], str(self.sub.resolve()))
        self.assertTrue(run_mock.call_args.kwargs["shell"])

    def test_fs_and_sessions_coordination(self):
        dk = DesktopController(cwd=self.root, auto_approve=True, full_exec=True)
        self.assertIn("hello.py", dk.fs_ls(str(self.sub)))
        self.assertIn("x = 1", dk.fs_read(str(self.sub / "hello.py")))
        dk.fs_edit(str(self.sub / "hello.py"), "x = 1", "x = 2")
        self.assertEqual((self.sub / "hello.py").read_text(encoding="utf-8"), "x = 2\n")

        porter_db = self.root / "porter.sqlite"
        _seed_porter(porter_db, str(self.sub))
        listing = dk.sessions("list", db_path=porter_db)
        self.assertIn("claude-code-demo", listing)
        sent = dk.sessions("message", to="claude-code-demo", message="continue fjord rink", db_path=porter_db)
        self.assertIn("sent Porter message", sent)


class MindIntegrationTests(base.MindCase):
    def test_mind_tools_include_models_git_sessions_use_workspace(self):
        dk = DesktopController(cwd=self.base, auto_approve=True, full_exec=True)
        mind = self.mind(desktop=dk)
        names = set(mind.tools())
        for expected in ("models", "git", "sessions", "use_workspace", "ls", "read_file", "grep", "edit", "write_file", "host_run"):
            self.assertIn(expected, names)
        proj = self.base / "demo_proj"
        proj.mkdir()
        out = mind.call_tool("use_workspace", {"path": str(proj)})
        self.assertIn("attached workspace", out)
        self.assertIsNotNone(mind.workspace)
        self.assertEqual(mind.workspace.root, proj.resolve())


if __name__ == "__main__":
    unittest.main()
