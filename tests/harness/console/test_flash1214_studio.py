"""End-to-end tests for Phase 10: Flash-1214 routes wired into Nexus Studio behind X-Kgirl-Token."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import tests.harness.console  # noqa: F401  (sys.path)
from kgirl.harness.console import server

FLASH_SRC = Path("~/work/kgirl-flash1214/src").expanduser()


class Flash1214StudioRoutesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="nexus-flash1214-")
        self.addCleanup(self.tmp.cleanup)
        self._old_env = {
            k: os.environ.get(k)
            for k in ("KGIRL_FLASH1214_CODE", "KGIRL_FLASH1214_HOME")
        }
        os.environ["KGIRL_FLASH1214_HOME"] = str(Path(self.tmp.name) / "flash1214_registry")
        os.environ["KGIRL_FLASH1214_CODE"] = str(FLASH_SRC)
        self.addCleanup(self._restore_env)

        self.token = "k" * 32
        server.Handler.console = SimpleNamespace(
            token=self.token,
            home=self.tmp.name,
            jobs=SimpleNamespace(list=lambda: []),
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def _restore_env(self) -> None:
        root_key = str((Path(self.tmp.name) / "flash1214_registry").resolve())
        with server._FLASH_LOCK:
            entry = server._FLASH_REGISTRIES.pop(root_key, None)
        if entry is not None:
            entry[0].close()
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def request(self, method: str, path: str, body: dict | None = None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=10)
        self.addCleanup(conn.close)
        if body is not None:
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
        r = conn.getresponse()
        return r, r.read()

    def test_auth_required_using_console_launch_token(self) -> None:
        for ep in ("status", "ledger"):
            self.assertEqual(self.request("GET", f"/api/studio/flash1214/{ep}")[0].status, 403, ep)
        for ep in ("swap", "rollback"):
            self.assertEqual(self.request("POST", f"/api/studio/flash1214/{ep}", {})[0].status, 403, ep)

    @unittest.skipUnless(FLASH_SRC.is_dir(), "flash1214 source absent")
    def test_e2e_concurrent_swap_ledger_and_rollback(self) -> None:
        reg, _, _ = server._flash1214_state(server.Handler.console)
        from kgirl.flash1214.vessel_registry import ArtifactRef, VesselManifest

        def make_m(vid: str, tag: str) -> VesselManifest:
            dig = hashlib.sha256(tag.encode()).hexdigest()
            return VesselManifest(
                vessel_id=vid,
                model_revision="phase10-test",
                architecture="fixture",
                artifacts=(ArtifactRef(vid, "sidecar", dig, len(tag)),),
                tokenizer_sha256=dig,
                template_sha256=dig,
                backend_name="tokenizer-bridge",
                backend_build="b13642",
                runtime_settings={"ctx": 32768},
                translation_map_version="ref-v1",
            )

        fp_q = reg.stage(make_m("qwen4-anchor", "qwen4"))
        fp_f = reg.stage(make_m("flash1214-sidecars", "flash"))
        reg.drain_and_swap("init-q", fp_q)

        hdr = {"X-Kgirl-Token": self.token}
        r, raw = self.request("GET", "/api/studio/flash1214/status", **hdr)
        self.assertEqual(r.status, 200)
        st = json.loads(raw)
        self.assertTrue(st["available"])
        self.assertTrue(st["production_hold"])
        self.assertEqual(st["active_fingerprint"], fp_q)
        self.assertIn("memory_pressure", st)

        # Hold a concurrent pinned request while Nexus Studio swaps to flash1214-sidecars.
        entered, release = threading.Event(), threading.Event()
        errors: list[str] = []

        def inflight():
            try:
                with reg.pin_request("studio-inflight-1") as pin:
                    entered.set()
                    release.wait(2.0)
                    if pin.fingerprint != fp_q:
                        errors.append("pin changed mid-flight")
            except Exception as exc:
                errors.append(repr(exc))

        t = threading.Thread(target=inflight, daemon=True)
        t.start()
        self.assertTrue(entered.wait(2.0))

        swap_box: dict = {}

        def do_swap():
            swap_box["res"] = self.request(
                "POST",
                "/api/studio/flash1214/swap",
                {"target_vessel_id": "flash1214-sidecars", "operation_id": "phase10-swap-1"},
                **hdr,
            )

        sw = threading.Thread(target=do_swap, daemon=True)
        sw.start()
        time.sleep(0.05)
        release.set()
        t.join(timeout=3.0)
        sw.join(timeout=3.0)

        self.assertEqual(errors, [])
        sr, sraw = swap_box["res"]
        self.assertEqual(sr.status, 200)
        sbody = json.loads(sraw)
        self.assertEqual(sbody["status"], "swapped")
        self.assertEqual(sbody["active_fingerprint"], fp_f)

        # Verify MatrixDB ledger is intact and updated.
        lr, lraw = self.request("GET", "/api/studio/flash1214/ledger", **hdr)
        self.assertEqual(lr.status, 200)
        lbody = json.loads(lraw)
        self.assertTrue(lbody["verified"])
        self.assertGreaterEqual(lbody["length"], 4)

        # Rollback back to qwen4-anchor.
        rr, rraw = self.request(
            "POST",
            "/api/studio/flash1214/rollback",
            {"operation_id": "phase10-rb-1"},
            **hdr,
        )
        self.assertEqual(rr.status, 200)
        self.assertEqual(json.loads(rraw)["active_fingerprint"], fp_q)


if __name__ == "__main__":
    unittest.main()
