"""Offline contract tests for second/voice_bridge.py and second.py WHO policy line (C3, §6)."""

import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import voice_bridge


def _wait_for(pred, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


class _FakeSpineServer:
    def __init__(self, sock_path: Path):
        self.sock_path = sock_path
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(str(sock_path))
        os.chmod(str(sock_path), 0o600)
        self.srv.listen(4)
        self.srv.settimeout(0.1)
        self.stop_ev = threading.Event()
        self.intents = []
        self.conns = []
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while not self.stop_ev.is_set():
            try:
                conn, _ = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.conns.append(conn)
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        buf = b""
        snap = {
            "available": True,
            "state": "OFF",
            "indicator": "○ off",
            "ptt_owner": None,
            "transcript_preview": True,
            "heard_text": "",
            "message": "",
        }
        try:
            conn.sendall((json.dumps(snap) + "\n").encode())
            while not self.stop_ev.is_set():
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    req = json.loads(line.decode())
                    self.intents.append(req)
                    if req.get("intent") == "arm":
                        snap = {
                            **snap,
                            "state": "ARMED",
                            "indicator": "◌ armed",
                            "message": "armed",
                        }
                    elif req.get("intent") == "ptt_down":
                        snap = {
                            **snap,
                            "state": "LISTENING",
                            "indicator": "● listening",
                            "ptt_owner": req.get("client"),
                        }
                    elif req.get("intent") == "cancel":
                        snap = {
                            **snap,
                            "state": "OFF",
                            "indicator": "○ off",
                            "ptt_owner": None,
                        }
                    conn.sendall((json.dumps(snap) + "\n").encode())
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self):
        self.stop_ev.set()
        for c in self.conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                c.close()
            except OSError:
                pass
        try:
            self.srv.close()
        except OSError:
            pass
        self.thread.join(timeout=1.5)


class VoiceBridgeTests(unittest.TestCase):
    def test_missing_socket_reports_unavailable_and_allows_fallback(self):
        with tempfile.TemporaryDirectory(prefix="kgvb-") as td:
            client = voice_bridge.SpineVoiceClient(Path(td) / "missing.sock")
            self.assertFalse(client.connect())
            self.assertEqual(client.state["state"], "OFF")
            self.assertEqual(client.state["indicator"], "○ off")
            self.assertEqual(client.state["message"], "voice helper unavailable")
            self.assertTrue(client.should_use_local_fallback())

    def test_connects_tracks_states_forbids_approval_intents_and_handles_helper_drop(
        self,
    ):
        with tempfile.TemporaryDirectory(prefix="kgvb-") as td:
            sock = Path(td) / "voice.sock"
            srv = _FakeSpineServer(sock)
            client = voice_bridge.SpineVoiceClient(sock, client_name="Cursor")
            self.addCleanup(client.close)
            self.assertTrue(client.connect())
            self.assertTrue(_wait_for(lambda: client.state["available"] is True))
            self.assertFalse(client.should_use_local_fallback())

            self.assertTrue(client.send_intent("arm"))
            self.assertTrue(_wait_for(lambda: client.state["state"] == "ARMED"))
            self.assertEqual(client.state["indicator"], "◌ armed")

            self.assertTrue(client.send_intent("ptt_down"))
            self.assertTrue(_wait_for(lambda: client.state["state"] == "LISTENING"))
            self.assertEqual(client.state["indicator"], "● listening")

            with self.assertRaises(ValueError):
                client.send_intent("approve")

            srv.close()
            self.assertTrue(
                _wait_for(lambda: client.state["message"] == "voice helper unavailable")
            )
            self.assertEqual(client.state["state"], "OFF")
            self.assertEqual(client.state["indicator"], "○ off")
            self.assertTrue(client.should_use_local_fallback())

    def test_second_py_who_reflects_spine_voice_tiers_and_asks_before_posting(self):
        src = (HERE / "second.py").read_text(encoding="utf-8")
        self.assertNotIn("You cannot open, run or change anything else", src)
        self.assertIn("Tier C", src)
        self.assertIn("Tier A", src)
        self.assertIn("Sending and posting wait for their yes", src)
        self.assertIn("voice_bridge", src)


if __name__ == "__main__":
    unittest.main()
