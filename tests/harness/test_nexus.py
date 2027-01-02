"""Offline unit tests for kgirl.harness.nexus: trajectory continuity, intuitive reasoning, and gated self-learning."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import tests.harness._fixtures  # noqa: F401
from kgirl.harness.agent_service.workspaces import JournalStore
from kgirl.harness.assistant import Assistant
from kgirl.harness.cli import main as cli_main
from kgirl.harness.mcp_server import MCPServer
from kgirl.harness.nexus import Nexus


class NexusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="kgirl-nexus-test-")
        self.root = Path(self.tmp.name)
        self.home = self.root / "home"
        self.proj = self.root / "proj"
        self.proj.mkdir(parents=True, exist_ok=True)
        (self.proj / "calc.py").write_text(
            "def compute_mean(xs):\n    return sum(xs) / len(xs)\n",
            encoding="utf-8",
        )
        (self.proj / "runner.py").write_text(
            "from calc import compute_mean\n\ndef run_pipeline(data):\n    return compute_mean(data)\n",
            encoding="utf-8",
        )
        self.assistant = Assistant(home=self.home)
        self.assistant.index([str(self.proj)])

    def tearDown(self) -> None:
        self.assistant.close()
        self.tmp.cleanup()

    def _add_active_trajectory(self, goal: str, steps: list[dict], support: int = 3, wins: float = 4.0) -> int:
        payload = json.dumps({"goal": goal, "steps": steps, "verify": ["python3", "-m", "pytest", "-q"]})
        fid = self.assistant.soup.add(
            f"trajectory: {goal}",
            kind="trajectory",
            source="user",
            scope="*",
            status="active",
            data=payload,
        )
        with self.assistant.soup._lock, self.assistant.soup.db:
            self.assistant.soup.db.execute(
                "UPDATE fragments SET support=?, wins=? WHERE id=?",
                (support, wins, fid),
            )
        return fid

    def test_trajectory_inspection_and_online_checkpoint(self) -> None:
        self._add_active_trajectory(
            "fix compute_mean empty input guard in calc.py",
            [{"op": "OPEN", "key": "calc.py"}, {"op": "EDIT", "key": "calc.py::compute_mean"}, {"op": "RUN"}],
        )
        nx = Nexus(self.assistant)
        summary = nx.inspect_trajectories()
        self.assertEqual(summary.active_trajectories, 1)
        self.assertEqual(summary.intuition_routines, 1)
        self.assertIn("System-1 routines: 1", summary.render())

        ckpt_dir = self.root / "ckpt"
        manifest = nx.checkpoint_trajectories(ckpt_dir)
        self.assertIn("soup.db", manifest["files"])
        self.assertTrue((ckpt_dir / "soup.db").is_file())
        self.assertTrue((ckpt_dir / "manifest.json").is_file())
        self.assertEqual(len(manifest["files"]["soup.db"]["sha256"]), 64)

    def test_dual_process_intuitive_reasoning_and_live_overlay(self) -> None:
        nx = Nexus(self.assistant)
        # 1. Novel goal with no matching trajectory -> System-2 deliberate
        novel = nx.reason("implement spectral wavelet denoise in runner.py", workspace=self.proj)
        self.assertEqual(novel.mode, "system2_deliberate")
        self.assertIsNone(novel.proposed_action)

        # 2. Add a verified trajectory + unindexed live function in workspace -> System-1 intuitive + live symbol
        self._add_active_trajectory(
            "fix compute_mean empty input guard in calc.py",
            [{"op": "OPEN", "key": "calc.py"}, {"op": "EDIT", "key": "calc.py::compute_mean"}, {"op": "RUN"}],
            support=4,
            wins=6.0,
        )
        (self.proj / "calc.py").write_text(
            "def compute_mean(xs):\n    return sum(xs) / len(xs)\n\ndef live_helper_guard(xs):\n    return bool(xs)\n",
            encoding="utf-8",
        )
        plan = nx.reason(
            "fix compute_mean and live_helper_guard empty input guard in calc.py",
            workspace=self.proj,
            threshold=0.55,
        )
        self.assertEqual(plan.mode, "system1_intuitive")
        self.assertEqual(plan.proposed_action, "OPEN calc.py")
        qualnames = {s["qualname"]: s["live"] for s in plan.live_symbols}
        self.assertIn("live_helper_guard", qualnames)
        self.assertTrue(qualnames["live_helper_guard"])
        self.assertIsNotNone(plan.blast_summary)
        self.assertGreaterEqual(plan.blast_summary["dependents"], 1)

    def test_monotone_self_learning_gates_and_zero_leakage(self) -> None:
        soup = self.assistant.soup
        # Staged MCP fragment must NEVER auto-promote
        mcp_id = soup.add("model-written note", kind="abstraction", source="mcp", status="staged")
        with soup._lock, soup.db:
            soup.db.execute("UPDATE fragments SET support=5, wins=8 WHERE id=?", (mcp_id,))

        # Verified non-manual proposal with support >= 2 and strong LCB should promote on live Enhance
        prop_id = soup.add("always guard empty sequences in compute_mean", kind="abstraction", source="jev", status="staged")
        with soup._lock, soup.db:
            soup.db.execute("UPDATE fragments SET support=3, wins=5 WHERE id=?", (prop_id,))

        nx = Nexus(self.assistant)
        ledger_before = len(soup.ledger(limit=1000))
        dry = nx.learn(dry_run=True)
        self.assertTrue(dry.dry_run)
        self.assertEqual(len(soup.ledger(limit=1000)), ledger_before)
        self.assertEqual(soup.get(prop_id).status, "staged")

        live = nx.learn(dry_run=False, offline=True)
        self.assertEqual(live.unreviewed_leakage, 0)
        self.assertEqual(soup.get(mcp_id).status, "staged")
        self.assertEqual(soup.get(prop_id).status, "active")

    def test_improve_gate_flags_risky_edits_and_blocks_positive_credit(self) -> None:
        fid = self.assistant.soup.add("some recalled tip", kind="fact", source="user", status="active")
        js = JournalStore(self.home / "agent_service" / "journal.db")
        try:
            js.record_change(
                str(self.proj),
                "calc.py",
                "def sq(n):\n    if n < 0:\n        raise ValueError('neg')\n    return n * n\n",
                "def sq(n):\n    if n == 7:\n        return 49\n    return n * n\n",
                caller="test",
                tool="patch",
            )
        finally:
            js.close()

        nx = Nexus(self.assistant)
        wins_before = self.assistant.soup.get(fid).wins
        rep = nx.learn(dry_run=False, offline=True, credit_ids=[fid], credit_win=True)
        improve_gate = next(g for g in rep.gates if g.tier == "improve")
        self.assertEqual(improve_gate.verdict, "FLAGGED")
        self.assertEqual(self.assistant.soup.get(fid).wins, wins_before)

    def test_cli_and_mcp_entrypoints(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["--home", str(self.home), "nexus", "status", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["home"], str(self.home))

        srv = MCPServer(self.assistant)
        try:
            resp = srv.handle(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "kgirl_nexus",
                        "arguments": {"action": "learn", "dry_run": True, "json": True},
                    },
                }
            )
            self.assertFalse(resp["result"]["isError"])
            data = json.loads(resp["result"]["content"][0]["text"])
            self.assertTrue(data["dry_run"])
            self.assertEqual(len(data["gates"]), 4)              # curate, credit, upgrade + verify (EFL L0, Holo chains)
            self.assertEqual(data["gates"][-1]["tier"], "verify")
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
