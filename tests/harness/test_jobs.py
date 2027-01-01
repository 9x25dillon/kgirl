"""Offline tests for agent_service.jobs: async job handles for long kgirl tools (phase-2 item 2.4).

Fake jobs are tiny Python child processes (a 180 s sleeper, a quick writer); one test runs the real `jobrun`
entry point on `kgirl_ls` against a temp workspace. No model, no GPU.
"""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness.agent_service.jobs import JobManager
from kgirl.harness.hermes.bus import Bus

SLEEPER = ("import sys, time, pathlib\nd = pathlib.Path(sys.argv[1])\nprint('working', flush=True)\n"
           "time.sleep(float(__import__('json').loads((d / 'request.json').read_text())['args'].get('secs', 180)))\n"
           "(d / 'result.json').write_text('{\"ok\": true, \"text\": \"slept\"}')\n")


def fake(job_dir: Path) -> list[str]:
    return [sys.executable, "-c", SLEEPER, str(job_dir)]


def wait_for(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


class JobManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bus = Bus()
        self.events = []
        self.bus.subscribe("agent_service.job.*", lambda env: self.events.append((env.topic, env.payload["id"])))
        self.jm = JobManager(self.tmp.name, bus=self.bus, command=fake, allowed=("kgirl_build", "jev_swarm_task"))
        self.addCleanup(self.jm.close)

    def test_start_is_instant_poll_shows_progress_and_cancel_stops_a_180s_job(self):
        t0 = time.monotonic()
        job = self.jm.start("kgirl_build", {"spec": "x", "workspace": "/w", "secs": 180}, "claude")
        self.assertLess(time.monotonic() - t0, 1.0)
        jid = job["job_id"]
        self.assertTrue(wait_for(lambda: self.jm.poll(jid, "claude")["status"] == "running"))
        self.assertTrue(wait_for(lambda: "working" in self.jm.poll(jid, "claude").get("log_tail", "")))
        st = self.jm.poll(jid, "claude")
        self.assertEqual((st["tool"], st["caller"], st["workspace"]), ("kgirl_build", "claude", "/w"))
        pid = st["pid"]
        t1 = time.monotonic()
        out = self.jm.cancel(jid, "claude")
        self.assertLess(time.monotonic() - t1, 5.0)
        self.assertEqual(out["status"], "cancelled")
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.assertEqual(self.jm.poll(jid, "claude")["status"], "cancelled")
        self.assertIn(("agent_service.job.start", jid), self.events)
        self.assertIn(("agent_service.job.cancel", jid), self.events)

    def test_finished_job_returns_its_result_and_emits_end(self):
        jid = self.jm.start("jev_swarm_task", {"goal": "g", "repo_path": "/r", "secs": 0}, "codex")["job_id"]
        self.assertTrue(wait_for(lambda: self.jm.poll(jid, "codex")["status"] == "done"))
        self.assertEqual(self.jm.poll(jid, "codex")["result"], "slept")
        self.assertTrue(wait_for(lambda: ("agent_service.job.end", jid) in self.events))

    def test_one_heavy_job_at_a_time_and_queued_cancel(self):
        a = self.jm.start("kgirl_build", {"secs": 1}, "qwen")["job_id"]
        b = self.jm.start("kgirl_build", {"secs": 0}, "qwen")["job_id"]
        c = self.jm.start("kgirl_build", {"secs": 0}, "qwen")["job_id"]
        self.assertTrue(wait_for(lambda: self.jm.poll(a, "qwen")["status"] == "running"))
        self.assertEqual(self.jm.poll(b, "qwen")["status"], "queued")
        self.assertEqual(self.jm.cancel(c, "qwen")["status"], "cancelled")      # never started
        self.assertTrue(wait_for(lambda: self.jm.poll(b, "qwen")["status"] == "done"))
        self.assertEqual(self.jm.poll(c, "qwen")["status"], "cancelled")
        self.assertIsNone(self.jm.poll(c, "qwen")["pid"])

    def test_callers_never_see_each_others_jobs(self):
        jid = self.jm.start("kgirl_build", {"secs": 0}, "claude")["job_id"]
        for op in (self.jm.poll, self.jm.cancel):
            with self.assertRaises(KeyError):
                op(jid, "agy")
        self.assertEqual(self.jm.list("agy"), [])
        self.assertEqual([j["id"] for j in self.jm.list("claude")], [jid])

    def test_only_long_tools_can_be_jobs(self):
        with self.assertRaises(ValueError):
            self.jm.start("kgirl_run", {"command": "ls"}, "claude")


class JobRunTests(unittest.TestCase):
    def test_real_child_runs_a_tool_through_jobrun(self):
        with tempfile.TemporaryDirectory() as td:
            home, ws = Path(td) / "home", Path(td) / "proj"
            ws.mkdir()
            (ws / "hello.py").write_text("print('hi')\n")
            jm = JobManager(home, allowed=("kgirl_ls",))
            self.addCleanup(jm.close)
            jid = jm.start("kgirl_ls", {"workspace": str(ws)}, "claude")["job_id"]
            self.assertTrue(wait_for(lambda: jm.poll(jid, "claude")["status"] in ("done", "failed"), timeout=60))
            st = jm.poll(jid, "claude")
            self.assertEqual(st["status"], "done", st)
            self.assertIn("hello.py", st["result"])
            self.assertEqual(json.loads((home / "agent_service" / "jobs" / jid / "request.json").read_text())["home"],
                             str(home))


if __name__ == "__main__":
    unittest.main()
