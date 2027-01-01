"""Contract v1 tests for Workspace Desk Step 1 (Commit C1).

Offline tests (no live model, no network, no real mic/screen):
1. Provenance stamped on every JobRecord / JobResult and safe additive JobLedger migration.
2. Explicit non-silent clipping metadata (`clipped`, `shown_bytes`, `total_bytes`, `full_result_ref`).
3. Human-only ApprovalBoundary: agent/MCP callers and missing/bad human nonce get 403 + audit row;
   fail-closed 403 when human_nonce is unset; digest mismatch returns 409 invalidated; expiry fails closed.
4. 4-state Capability descriptor never reports `verified` on import-only or mismatched commit_sha.
5. Unified `job_mcp_*` mirroring from `agent_service.jobs.JobManager` into `console_jobs.db`.
6. `/api/desk/lanes` returns 4 canonical lanes + commit_drift detection + runtime terminal_resolution.
"""

from __future__ import annotations

import http.client
import json
import sqlite3
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import tests.harness.console  # noqa: F401  (sys.path)
from kgirl.harness.agent_service.jobs import JobManager as DaemonJobManager
from kgirl.harness.console.capabilities import build_capability_records
from kgirl.harness.console.core import (
    Approvals,
    Console,
    Hub,
    JobManager,
    compute_action_digest,
    resolve_terminal_emulator,
)
from kgirl.harness.console.server import Handler
from kgirl.harness.console.store import JobLedger, clip_preview


class LedgerMigrationAndClippingTests(unittest.TestCase):
    def test_pre_contract_schema_migrates_safely_without_data_loss(self):
        with tempfile.TemporaryDirectory(prefix="kgc1-") as td:
            db = Path(td) / "console_jobs.db"
            con = sqlite3.connect(str(db))
            con.execute(
                """
                CREATE TABLE jobs (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL, label TEXT NOT NULL,
                    status TEXT NOT NULL, created REAL NOT NULL, ended REAL,
                    error TEXT NOT NULL DEFAULT '', owner TEXT NOT NULL DEFAULT 'console',
                    workspace TEXT NOT NULL DEFAULT '', result_json TEXT,
                    primary_text TEXT NOT NULL DEFAULT '', char_count INTEGER NOT NULL DEFAULT 0,
                    byte_count INTEGER NOT NULL DEFAULT 0, result_version INTEGER NOT NULL DEFAULT 0,
                    last_event_seq INTEGER NOT NULL DEFAULT 0, last_event_ts REAL NOT NULL DEFAULT 0
                )
                """
            )
            con.execute(
                "INSERT INTO jobs (id, kind, label, status, created, primary_text, char_count, byte_count) "
                "VALUES ('abc123', 'chat', 'old job', 'done', 100.0, 'hello world', 11, 11)"
            )
            con.commit()
            con.close()

            ledger = JobLedger(db)
            self.addCleanup(ledger.close)
            got = ledger.get_full("abc123")
            self.assertIsNotNone(got)
            self.assertEqual(got["primary_text"], "hello world")
            self.assertEqual(got["total_bytes"], 11)
            self.assertEqual(got["shown_bytes"], 11)
            self.assertFalse(got["clipped"])
            self.assertEqual(got["full_result_ref"], "/api/jobs/abc123/output")
            self.assertEqual(got["provenance"], {})
            self.assertEqual(got["origin"], {})

    def test_clip_preview_is_utf8_safe_and_never_silent(self):
        raw = "héllo " * 20
        full_ref = "/api/jobs/deadbeef/output"
        prev = clip_preview(raw, 17, full_ref)
        self.assertTrue(prev["clipped"])
        self.assertEqual(prev["total_bytes"], len(raw.encode("utf-8")))
        self.assertLessEqual(prev["shown_bytes"], 17)
        self.assertLess(prev["shown_bytes"], prev["total_bytes"])
        self.assertEqual(prev["full_result_ref"], full_ref)
        prev["text"].encode("utf-8")  # valid UTF-8, no broken surrogate/partial byte

    def test_job_manager_stamps_provenance_and_unclipped_metadata(self):
        with tempfile.TemporaryDirectory(prefix="kgc1-") as td:
            ledger = JobLedger(Path(td) / "console_jobs.db")
            self.addCleanup(ledger.close)
            hub = Hub()
            prov = {
                "codebase_path": td,
                "git_branch": "feat/lane-c-desk-voice",
                "commit_sha": "deadbeef1234567890",
                "dirty": False,
                "dirty_digest": None,
                "environment_mode": "scratch",
            }
            jm = JobManager(hub, ledger=ledger, workspace=td, provenance=prov)
            job = jm.start("ask", "test provenance", lambda emit: {"text": "A" * 500})
            deadline = time.time() + 5.0
            while job.status == "running" and time.time() < deadline:
                time.sleep(0.01)
            full = jm.get_full(job.id)
            self.assertEqual(full["status"], "done")
            self.assertEqual(full["provenance"]["commit_sha"], "deadbeef1234567890")
            self.assertFalse(full["clipped"])
            self.assertEqual(full["shown_bytes"], 500)
            self.assertEqual(full["total_bytes"], 500)
            self.assertEqual(full["summary_preview"]["clipped"], True)
            self.assertEqual(full["summary_preview"]["total_bytes"], 500)
            self.assertEqual(
                full["summary_preview"]["full_result_ref"], f"/api/jobs/{job.id}/output"
            )


class ApprovalBoundaryHttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="kgc1-apr-")
        self.addCleanup(self.tmp.cleanup)
        self.token = "test-tok-c1"
        self.nonce = "human-only-nonce-c1"
        self.hub = Hub()
        self.ledger = JobLedger(Path(self.tmp.name) / "console_jobs.db")
        self.addCleanup(self.ledger.close)
        self.prov = {
            "commit_sha": "abc1234def5678",
            "git_branch": "feat/lane-c-desk-voice",
        }
        self.approvals = Approvals(
            self.hub,
            timeout=5.0,
            audit_cb=self.ledger.record_approval_audit,
            provenance=self.prov,
        )
        self.console_stub = SimpleNamespace(
            token=self.token,
            human_nonce=self.nonce,
            ledger=self.ledger,
            approvals=self.approvals,
            provenance=self.prov,
            jobs=SimpleNamespace(list=lambda limit=100: []),
        )
        Handler.console = self.console_stub
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def _post(self, path, body, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        hdrs = {"X-Kgirl-Token": self.token, "Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        conn.request("POST", path, body=json.dumps(body), headers=hdrs)
        resp = conn.getresponse()
        data = json.loads(resp.read())
        conn.close()
        return resp.status, data

    def _start_approval(self, detail="echo hi", ttl_s=5.0):
        outcome = []
        t = threading.Thread(
            target=lambda: outcome.append(
                self.approvals.ask(
                    "Run command?",
                    detail,
                    action_kind="shell_exec",
                    target="/tmp/x",
                    workspace="/tmp",
                    ttl_s=ttl_s,
                )
            ),
            daemon=True,
        )
        t.start()
        deadline = time.time() + 2.0
        while not self.approvals.pending() and time.time() < deadline:
            time.sleep(0.01)
        return self.approvals.pending()[0], t, outcome

    def test_agent_and_missing_nonce_are_rejected_403_and_audited(self):
        ap, t, outcome = self._start_approval()
        st1, d1 = self._post(
            "/api/approve",
            {
                "id": ap["id"],
                "yes": True,
                "action_digest_sha256": ap["action_digest_sha256"],
            },
            headers={"X-Kgirl-Human-Nonce": self.nonce, "X-Kgirl-Actor-Kind": "agent"},
        )
        self.assertEqual(st1, 403)
        self.assertEqual(d1["state"], "forbidden")

        st2, _ = self._post(
            "/api/approve",
            {
                "id": ap["id"],
                "yes": True,
                "action_digest_sha256": ap["action_digest_sha256"],
            },
        )
        self.assertEqual(st2, 403)

        # Clean fail-closed when human_nonce is unset
        self.console_stub.human_nonce = ""
        st3, _ = self._post(
            "/api/approve",
            {
                "id": ap["id"],
                "yes": True,
                "action_digest_sha256": ap["action_digest_sha256"],
            },
            headers={"X-Kgirl-Human-Nonce": self.nonce},
        )
        self.assertEqual(st3, 403)
        self.console_stub.human_nonce = self.nonce

        # Valid human decision still works
        st4, d4 = self._post(
            f"/api/approvals/{ap['id']}/decide",
            {"yes": True, "action_digest_sha256": ap["action_digest_sha256"]},
            headers={"X-Kgirl-Human-Nonce": self.nonce},
        )
        t.join(timeout=2.0)
        self.assertEqual(st4, 200)
        self.assertEqual(d4["state"], "approved")
        self.assertEqual(outcome, [True])

        audits = self.ledger.list_approval_audit()
        states = [a["state"] for a in audits]
        self.assertIn("rejected_non_human", states)
        self.assertIn("approved", states)

    def test_digest_mismatch_invalidates_and_returns_409(self):
        ap, t, outcome = self._start_approval(detail="diff v1")
        st, data = self._post(
            "/api/approve",
            {"id": ap["id"], "yes": True, "action_digest_sha256": "0" * 64},
            headers={"X-Kgirl-Human-Nonce": self.nonce},
        )
        t.join(timeout=2.0)
        self.assertEqual(st, 409)
        self.assertEqual(data["state"], "invalidated")
        self.assertEqual(outcome, [False])

    def test_action_digest_changes_on_payload_or_commit_change(self):
        d1 = compute_action_digest("file_write", "a.py", "x=1", "/ws", "aaa")
        d2 = compute_action_digest("file_write", "a.py", "x=2", "/ws", "aaa")
        d3 = compute_action_digest("file_write", "a.py", "x=1", "/ws", "bbb")
        self.assertNotEqual(d1, d2)
        self.assertNotEqual(d1, d3)

    def test_expired_approval_fails_closed(self):
        ap, t, outcome = self._start_approval(ttl_s=0.06)
        time.sleep(0.12)
        t.join(timeout=2.0)
        self.assertEqual(outcome, [False])
        states = [a["state"] for a in self.ledger.list_approval_audit()]
        self.assertIn("expired", states)


class CapabilityAndMirrorTests(unittest.TestCase):
    def test_capabilities_never_report_verified_on_import_only_or_wrong_commit(self):
        fake = SimpleNamespace(desktop=object())
        prov = {
            "commit_sha": "1111111111111111",
            "git_branch": "feat/lane-c-desk-voice",
        }
        ev = {
            "console.desk": {
                "level": "import",
                "passed": True,
                "verified_commit": "1111111111111111",
                "command_or_ref": "import kgirl.harness.console",
            },
            "harness.mcp": {
                "level": "L2",
                "passed": True,
                "verified_commit": "2222222222222222",
                "command_or_ref": "tests/harness/test_mcp.py",
            },
            "harness.daemon": {
                "level": "L2",
                "passed": True,
                "verified_commit": "1111111111111111",
                "command_or_ref": "tests/harness/console/test_daemon_bridge.py",
            },
        }
        caps = {
            c["id"]: c
            for c in build_capability_records(
                fake,
                provenance=prov,
                daemon_running=True,
                mcp_count=5,
                evidence_records=ev,
            )
        }
        self.assertEqual(caps["console.desk"]["status"], "untested")
        self.assertIn("loads only", caps["console.desk"]["status_reason"])
        self.assertEqual(caps["harness.mcp"]["status"], "untested")
        self.assertEqual(caps["harness.daemon"]["status"], "verified")
        self.assertEqual(caps["dual.autopilot"]["status"], "unavailable")
        self.assertEqual(caps["harness.voice"]["status"], "unavailable")

    def test_agent_service_jobs_mirror_into_unified_job_ledger(self):
        with tempfile.TemporaryDirectory(prefix="kgc1-mir-") as td:
            home = Path(td)
            script = (
                "import json, pathlib, sys; "
                "d = pathlib.Path(sys.argv[1]); "
                "(d / 'result.json').write_text(json.dumps({'ok': True, 'text': 'mirrored result'}))"
            )
            import sys

            dm = DaemonJobManager(
                home,
                command=lambda jdir: [sys.executable, "-c", script, str(jdir)],
            )
            self.addCleanup(dm.close)
            started = dm.start("kgirl_build", {"workspace": td}, "codex")
            deadline = time.time() + 5.0
            while time.time() < deadline:
                p = dm.poll(started["job_id"], "codex")
                if p["status"] == "done":
                    break
                time.sleep(0.05)

            ledger = JobLedger(home / "console_jobs.db", recover=False)
            self.addCleanup(ledger.close)
            expected_id = "job_mcp_" + started["job_id"].removeprefix("job_")
            mirrored = None
            end_wait = time.time() + 2.0
            while time.time() < end_wait:
                mirrored = ledger.get_full(expected_id)
                if mirrored and mirrored["status"] == "done":
                    break
                time.sleep(0.02)
            self.assertIsNotNone(mirrored)
            self.assertEqual(mirrored["kind"], "mcp")
            self.assertEqual(mirrored["status"], "done")
            self.assertEqual(mirrored["origin"]["actor_name"], "codex")
            self.assertEqual(mirrored["primary_text"], "mirrored result")

    def test_desk_lanes_commit_drift_and_terminal_resolver(self):
        with tempfile.TemporaryDirectory(prefix="kgc1-ln-") as td:
            root = Path(td)
            ledger = JobLedger(root / "console_jobs.db")
            self.addCleanup(ledger.close)
            ledger.record_start(
                "job_mcp_01",
                "mcp",
                "other commit",
                time.time(),
                provenance={"commit_sha": "bbbbbbb"},
                origin={"actor_name": "codex"},
            )
            stub = SimpleNamespace(
                provenance={"commit_sha": "aaaaaaa"},
                jobs=SimpleNamespace(
                    list=lambda limit=100: ledger.list_summaries(limit=limit)
                ),
                approvals=SimpleNamespace(pending=lambda: []),
            )
            res = Console.desk_lanes(stub, porter_db=root / "missing_porter.sqlite")
            self.assertEqual(len(res["lanes"]), 4)
            self.assertTrue(res["commit_drift"])
            self.assertEqual(sorted(res["commits_seen"]), ["aaaaaaa", "bbbbbbb"])
            term = resolve_terminal_emulator()
            self.assertIn("installed_candidates", term)
            self.assertIn("resolved", term)

    def test_console_mints_distinct_non_empty_human_nonce_and_scopes_to_index(self):
        import os
        from kgirl.harness.assistant import Assistant
        from kgirl.harness.hermes.router import BUILD, CHAT, JEV, SCOUT, SMITH, Router

        empty_router = Router({r: [] for r in (SCOUT, SMITH, JEV, CHAT, BUILD)})
        with tempfile.TemporaryDirectory(prefix="kgc1-nonce-") as td:
            root = Path(td)
            a1 = Assistant(
                home=root / "h1", router=empty_router, trace=False, life=False
            )
            self.addCleanup(a1.close)
            c1 = Console(a1, enable_desktop=False, daemon_bridge=False)
            self.addCleanup(c1.close)

            a2 = Assistant(
                home=root / "h2", router=empty_router, trace=False, life=False
            )
            self.addCleanup(a2.close)
            c2 = Console(a2, enable_desktop=False, daemon_bridge=False)
            self.addCleanup(c2.close)

            self.assertTrue(c1.human_nonce)
            self.assertGreaterEqual(len(c1.human_nonce), 32)
            self.assertNotEqual(c1.human_nonce, c1.token)
            self.assertNotEqual(c1.human_nonce, c2.human_nonce)
            self.assertNotIn(c1.human_nonce, os.environ.values())

            Handler.console = c1
            httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            httpd.daemon_threads = True
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)

            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("GET", "/")
            r_idx = conn.getresponse()
            idx_body = r_idx.read()
            self.assertEqual(r_idx.status, 200)
            self.assertIn(c1.human_nonce.encode(), idx_body)
            self.assertNotIn(b"__KGIRL_HUMAN_NONCE__", idx_body)

            conn.request("GET", "/static/app.js")
            r_js = conn.getresponse()
            js_body = r_js.read()
            self.assertEqual(r_js.status, 200)
            self.assertNotIn(c1.human_nonce.encode(), js_body)

            outcome = []
            t = threading.Thread(
                target=lambda: outcome.append(
                    c1.approvals.ask(
                        "Approve?",
                        "echo ok",
                        action_kind="shell_exec",
                        target="/tmp/t",
                        ttl_s=5.0,
                    )
                ),
                daemon=True,
            )
            t.start()
            deadline = time.time() + 2.0
            while not c1.approvals.pending() and time.time() < deadline:
                time.sleep(0.01)
            ap = c1.approvals.pending()[0]

            # Missing nonce -> 403
            conn.request(
                "POST",
                "/api/approve",
                body=json.dumps(
                    {
                        "id": ap["id"],
                        "yes": True,
                        "action_digest_sha256": ap["action_digest_sha256"],
                    }
                ),
                headers={"X-Kgirl-Token": c1.token, "Content-Type": "application/json"},
            )
            r_no = conn.getresponse()
            r_no.read()
            self.assertEqual(r_no.status, 403)

            # Real minted human_nonce -> 200 approved
            conn.request(
                "POST",
                "/api/approve",
                body=json.dumps(
                    {
                        "id": ap["id"],
                        "yes": True,
                        "action_digest_sha256": ap["action_digest_sha256"],
                    }
                ),
                headers={
                    "X-Kgirl-Token": c1.token,
                    "X-Kgirl-Human-Nonce": c1.human_nonce,
                    "Content-Type": "application/json",
                },
            )
            r_ok = conn.getresponse()
            ok_data = json.loads(r_ok.read())
            conn.close()
            t.join(timeout=2.0)
            self.assertEqual(r_ok.status, 200)
            self.assertEqual(ok_data["state"], "approved")
            self.assertEqual(outcome, [True])


if __name__ == "__main__":
    unittest.main()
