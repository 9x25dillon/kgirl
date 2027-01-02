"""Shared local Unix-domain-socket daemon and transparent stdio MCP proxy.

Why a local Unix-socket daemon (`$KGIRL_HOME/agent.sock`, mode 0600)?
- All four CLIs (Claude Code, Antigravity, Codex, Qwen Code) already launch `kgirl mcp` over stdio.
- Instead of 4 separate processes competing blindly for one 8 GB GPU (RTX 2080 SUPER) and holding
  separate in-memory states, `kgirl mcp` (when `KGIRL_MCP_DAEMON=1`) forwards JSON-RPC requests to
  one shared local daemon over a private Unix socket — zero open network ports, zero DNS rebinding,
  shared GPU serialization, shared live job tracking, and shared Hermes Bus trace.
- If the daemon is unavailable (e.g., inside a restricted sandbox or isolated unit test), `kgirl mcp`
  transparently falls back to in-process standalone mode while still sharing `journal.db`.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from ..assistant import Assistant
from ..hermes.bus import _summarize


def default_socket_path(home: Path) -> Path:
    raw = os.environ.get("KGIRL_AGENT_SOCKET", "").strip()
    return Path(raw).expanduser() if raw else (Path(home) / "agent.sock")


def default_pid_path(home: Path) -> Path:
    return Path(home) / "agent.pid"


def default_log_path(home: Path) -> Path:
    return Path(home) / "agent.log"


def daemon_enabled() -> bool:
    return os.environ.get("KGIRL_MCP_DAEMON") == "1"


def _rpc_once(
    sock_path: Path, msg: dict[str, Any], timeout: float = 2.0
) -> dict[str, Any] | None:
    """Send one JSON-RPC request to the daemon socket and return its parsed reply."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(sock_path))
        s.sendall((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
        if not buf.strip():
            return None
        return json.loads(buf.split(b"\n", 1)[0].decode("utf-8"))
    finally:
        s.close()


def daemon_ping(sock_path: Path, timeout: float = 0.5) -> bool:
    if not sock_path.exists():
        return False
    try:
        resp = _rpc_once(
            sock_path,
            {"jsonrpc": "2.0", "id": 0, "method": "ping", "params": {}},
            timeout=timeout,
        )
        return isinstance(resp, dict) and "result" in resp
    except (OSError, ValueError):
        return False


def daemon_status(
    home: Path, sock_path: Path | None = None, timeout: float = 2.0
) -> dict[str, Any]:
    sock = sock_path or default_socket_path(home)
    if not daemon_ping(sock, timeout=min(timeout, 0.8)):
        return {
            "running": False,
            "socket": str(sock),
            "kgirl_home": str(home),
            "kgirl_code": os.environ.get("KGIRL_CODE", ""),
        }
    try:
        resp = _rpc_once(
            sock,
            {"jsonrpc": "2.0", "id": 1, "method": "daemon/status", "params": {}},
            timeout=timeout,
        )
        if isinstance(resp, dict) and isinstance(resp.get("result"), dict):
            data = dict(resp["result"])
            data["running"] = True
            cur_code = os.environ.get("KGIRL_CODE", "")
            if (
                cur_code
                and data.get("kgirl_code")
                and str(Path(cur_code).resolve())
                != str(Path(data["kgirl_code"]).resolve())
            ):
                data["stale_code"] = True
            return data
    except (OSError, ValueError) as exc:
        return {"running": False, "socket": str(sock), "error": str(exc)}
    return {"running": False, "socket": str(sock)}


def daemon_events(
    home: Path,
    *,
    since_seq: int = 0,
    limit: int = 100,
    sock_path: Path | None = None,
    timeout: float = 0.8,
) -> dict[str, Any]:
    """Fetch buffered bus/MCP events from the running local daemon since `since_seq`."""
    sock = sock_path or default_socket_path(home)
    if not sock.exists():
        return {"running": False, "seq": 0, "events": []}
    try:
        resp = _rpc_once(
            sock,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "daemon/events",
                "params": {"since_seq": int(since_seq), "limit": int(limit)},
            },
            timeout=timeout,
        )
        if isinstance(resp, dict) and isinstance(resp.get("result"), dict):
            return {"running": True, **resp["result"]}
    except (OSError, ValueError):
        pass
    return {"running": False, "seq": 0, "events": []}


def stop_daemon(
    home: Path, sock_path: Path | None = None, timeout: float = 5.0
) -> bool:
    """Gracefully shut down a running daemon via JSON-RPC, falling back to SIGTERM on its recorded PID."""
    sock = sock_path or default_socket_path(home)
    pid_file = default_pid_path(home)
    stopped = False
    if daemon_ping(sock, timeout=0.5):
        try:
            _rpc_once(
                sock,
                {"jsonrpc": "2.0", "id": 1, "method": "daemon/shutdown", "params": {}},
                timeout=2.0,
            )
        except (OSError, ValueError):
            pass
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not daemon_ping(sock, timeout=0.2):
                stopped = True
                break
            time.sleep(0.05)
    if not stopped and pid_file.is_file():
        try:
            info = json.loads(pid_file.read_text(encoding="utf-8"))
            pid = int(info.get("pid", 0))
            if pid > 0 and pid != os.getpid():
                os.kill(pid, signal.SIGTERM)
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        stopped = True
                        break
                    time.sleep(0.05)
        except (OSError, ValueError):
            pass
    if stopped:
        for stale in (sock, pid_file):
            try:
                if stale.exists():
                    stale.unlink()
            except OSError:
                pass
    return stopped


def ensure_daemon(
    home: Path, sock_path: Path | None = None, timeout: float = 5.0
) -> Path | None:
    """Return the socket path of a live daemon, starting one in the background if needed.

    Uses a flock on `$KGIRL_HOME/agent.start.lock` so simultaneous CLI launches never spawn
    duplicate daemons. Returns `None` if auto-start fails (caller falls back to standalone mode).
    """
    sock = sock_path or default_socket_path(home)
    if len(str(sock)) > 100:
        return None  # AF_UNIX path length guard
    if daemon_ping(sock, timeout=0.4):
        return sock

    home.mkdir(parents=True, exist_ok=True)
    lock_path = home / "agent.start.lock"
    try:
        lock_fd = open(lock_path, "w", encoding="utf-8")
    except OSError:
        return None
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
        if daemon_ping(sock, timeout=0.4):
            return sock
        log_path = default_log_path(home)
        env = dict(os.environ)
        env["KGIRL_AGENT_SOCKET"] = str(sock)
        with open(log_path, "a", encoding="utf-8") as log_f:
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "kgirl.harness",
                    "--home",
                    str(home),
                    "daemon",
                    "serve",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=log_f,
                start_new_session=True,
                env=env,
                close_fds=True,
            )
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if daemon_ping(sock, timeout=0.25):
                return sock
            time.sleep(0.05)
        return None
    except OSError:
        return None
    finally:
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        lock_fd.close()


def _strip_session_keys(obj: Any) -> Any:
    """Client-supplied _session/_caller/resume_token keys are stripped; identity is server-minted only (guild M1 §8.6)."""
    if isinstance(obj, dict):
        return {
            k: _strip_session_keys(v)
            for k, v in obj.items()
            if k not in ("_session", "resume_token")
        }
    if isinstance(obj, list):
        return [_strip_session_keys(v) for v in obj]
    return obj


def _peer_uid(conn: socket.socket) -> int:
    """Best-effort peer uid from SO_PEERCRED on Unix sockets; falls back to current uid."""
    so_peercred = getattr(socket, "SO_PEERCRED", None)
    if so_peercred is not None:
        try:
            creds = conn.getsockopt(
                socket.SOL_SOCKET, so_peercred, struct.calcsize("3i")
            )
            _pid, uid, _gid = struct.unpack("3i", creds)
            return int(uid)
        except OSError:
            pass
    return os.getuid()


class _DaemonRequestHandler(socketserver.StreamRequestHandler):
    """Handles one persistent client connection over the Unix socket (newline-delimited JSON-RPC)."""

    def handle(self) -> None:
        srv: DaemonServer = self.server  # type: ignore[assignment]
        client_name = "mcp"
        sid: str | None = None
        peer_uid = _peer_uid(self.connection)
        srv.client_connected()
        try:
            for raw in self.rfile:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "parse error"},
                    }
                else:
                    if not isinstance(msg, dict):
                        resp = {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "invalid request"},
                        }
                    else:
                        method = msg.get("method", "")
                        params = msg.get("params") or {}
                        resume_attempted = False
                        resumed = False
                        next_resume_token: str | None = None
                        if method == "initialize":
                            raw_token = (
                                params.get("resume_token")
                                if isinstance(params, dict)
                                else None
                            )
                            if sid is None and raw_token is not None:
                                resume_attempted = True
                                resumed_sid = srv.consume_resume_token(
                                    str(raw_token), uid=peer_uid
                                )
                                if resumed_sid is not None:
                                    sid = resumed_sid
                                    resumed = True
                            if sid is None:
                                sid = "s_" + secrets.token_hex(16)
                                srv.register_live_sid(sid)
                            next_resume_token = srv.mint_resume_token(sid, uid=peer_uid)
                            cinfo = params.get("clientInfo") or {}
                            if isinstance(cinfo, dict) and cinfo.get("name"):
                                client_name = str(cinfo["name"])[:48]
                        elif sid is None and method == "tools/call":
                            sid = "s_" + secrets.token_hex(16)
                            srv.register_live_sid(sid)
                        resp = srv.dispatch(
                            msg,
                            client_name=client_name,
                            session_id=sid,
                            resume_token=next_resume_token,
                            resumed=resumed if resume_attempted else None,
                        )
                if resp is not None:
                    self.wfile.write(
                        (json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8")
                    )
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            srv.release_live_sid(sid)
            srv.client_disconnected()


class DaemonServer(socketserver.ThreadingUnixStreamServer):
    """Multi-client local Unix-socket server wrapping one shared `MCPServer` + `CodingService`."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, assistant: Assistant, sock_path: Path | None = None):
        from ..mcp_server import MCPServer

        self.a = assistant
        self.sock_path = sock_path or default_socket_path(assistant.home)
        self.pid_path = default_pid_path(assistant.home)
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        if daemon_ping(self.sock_path, timeout=0.4):
            raise RuntimeError(f"kgirl daemon is already running at {self.sock_path}")
        if self.sock_path.exists():
            try:
                self.sock_path.unlink()
            except OSError:
                pass
        self.mcp = MCPServer(
            assistant, service_mode="daemon", socket_path=str(self.sock_path)
        )
        self._clients_lock = threading.Lock()
        self._clients_active = 0
        self._requests_total = 0
        self._sessions_lock = threading.Lock()
        self._active_sids: set[str] = set()
        self._resume_tokens: dict[str, tuple[str, int, float]] = {}
        self._events_lock = threading.Lock()
        self._event_seq = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=500)
        self._bus_token = self.a.bus.subscribe(
            "*", self._on_bus_event, name="daemon-bridge"
        )
        super().__init__(str(self.sock_path), _DaemonRequestHandler)
        try:
            os.chmod(self.sock_path, 0o600)
        except OSError:
            pass
        self._write_pid()

    def _write_pid(self) -> None:
        meta = {
            "pid": os.getpid(),
            "socket": str(self.sock_path),
            "kgirl_home": str(self.a.home),
            "kgirl_code": os.environ.get("KGIRL_CODE", ""),
            "started_at": time.time(),
        }
        try:
            self.pid_path.write_text(
                json.dumps(meta, indent=2) + "\n", encoding="utf-8"
            )
            os.chmod(self.pid_path, 0o600)
        except OSError:
            pass

    def client_connected(self) -> None:
        with self._clients_lock:
            self._clients_active += 1

    def client_disconnected(self) -> None:
        with self._clients_lock:
            self._clients_active = max(0, self._clients_active - 1)

    def register_live_sid(self, sid: str) -> None:
        with self._sessions_lock:
            self._active_sids.add(sid)

    def release_live_sid(self, sid: str | None) -> None:
        if not sid:
            return
        with self._sessions_lock:
            self._active_sids.discard(sid)

    def mint_resume_token(self, sid: str, *, uid: int, ttl_s: float = 300.0) -> str:
        """Issue one single-use hashed resume token bound to `(sid, uid)`."""
        raw = "rt_" + secrets.token_hex(16)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        now = time.monotonic()
        with self._sessions_lock:
            if len(self._resume_tokens) >= 4096:
                expired = [
                    k for k, (_s, _u, exp) in self._resume_tokens.items() if exp <= now
                ]
                for k in expired:
                    self._resume_tokens.pop(k, None)
                if len(self._resume_tokens) >= 4096:
                    oldest = next(iter(self._resume_tokens))
                    self._resume_tokens.pop(oldest, None)
            self._resume_tokens[digest] = (sid, int(uid), now + max(1.0, float(ttl_s)))
        return raw

    def consume_resume_token(
        self, token: str, *, uid: int, wait_s: float = 0.25
    ) -> str | None:
        """Atomically consume a single-use resume token; requires same uid, unexpired, and no live holder."""
        if (
            not isinstance(token, str)
            or not token.startswith("rt_")
            or len(token) != 35
        ):
            return None
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with self._sessions_lock:
            entry = self._resume_tokens.pop(digest, None)
        if entry is None:
            return None
        sid, tok_uid, expires_at = entry
        if tok_uid != int(uid) or time.monotonic() > expires_at:
            return None
        deadline = time.monotonic() + max(0.0, float(wait_s))
        while True:
            with self._sessions_lock:
                if sid not in self._active_sids:
                    self._active_sids.add(sid)
                    return sid
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.01)

    def _on_bus_event(self, env) -> None:
        with self._events_lock:
            self._event_seq += 1
            self._events.append(
                {
                    "seq": self._event_seq,
                    "ts": env.ts,
                    "topic": env.topic,
                    "sender": env.sender,
                    "payload": _summarize(env.payload, limit=400),
                    "id": env.id,
                    "correlation_id": env.correlation_id,
                }
            )

    def dispatch(
        self,
        msg: dict[str, Any],
        *,
        client_name: str = "mcp",
        session_id: str | None = None,
        resume_token: str | None = None,
        resumed: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._clients_lock:
            self._requests_total += 1
        if "params" in msg:
            msg = {**msg, "params": _strip_session_keys(msg["params"])}
        mid = msg.get("id")
        method = msg.get("method", "")
        if method == "daemon/status":
            st = self.mcp.service.status(
                socket_path=str(self.sock_path), include_gpu=False
            )
            with self._clients_lock:
                st["connected_clients"] = self._clients_active
                st["requests_total"] = self._requests_total
            with self._events_lock:
                st["event_seq"] = self._event_seq
            st["edge_resources"] = getattr(self, "edge_resources", {})
            return {"jsonrpc": "2.0", "id": mid, "result": st}
        if method == "daemon/events":
            params = dict(msg.get("params") or {})
            since = int(params.get("since_seq", 0) or 0)
            limit = max(1, min(500, int(params.get("limit", 100) or 100)))
            with self._events_lock:
                seq = self._event_seq
                items = [e for e in self._events if e["seq"] > since][:limit]
            return {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {"seq": seq, "events": items},
            }
        if method == "daemon/shutdown":
            threading.Thread(
                target=self.shutdown, daemon=True, name="kgirl-daemon-stop"
            ).start()
            return {"jsonrpc": "2.0", "id": mid, "result": {"ok": True}}
        # Inject client_name into tool calls when caller wasn't explicitly specified, and publish bridge telemetry.
        if method == "tools/call":
            params = dict(msg.get("params") or {})
            tool_name = str(params.get("name") or "")
            args = dict(params.get("arguments") or {})
            if session_id is not None:
                args["_session"] = session_id
            if client_name and not args.get("caller"):
                args["_caller"] = client_name
            effective_caller = str(
                args.get("caller") or args.get("_caller") or client_name
            )
            ws_hint = str(
                args.get("workspace") or args.get("repo_path") or args.get("repo") or ""
            )
            params["arguments"] = args
            msg = {**msg, "params": params}
            t0 = time.perf_counter()
            self.a.bus.publish(
                "daemon.mcp.call",
                {"tool": tool_name, "caller": effective_caller, "workspace": ws_hint},
                sender=effective_caller,
            )
            resp = self.mcp.handle(msg)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            is_err = bool(((resp or {}).get("result") or {}).get("isError")) or (
                "error" in (resp or {})
            )
            self.a.bus.publish(
                "daemon.mcp.done",
                {
                    "tool": tool_name,
                    "caller": effective_caller,
                    "workspace": ws_hint,
                    "ms": ms,
                    "isError": is_err,
                },
                sender=effective_caller,
            )
            return resp
        resp = self.mcp.handle(msg)
        if (
            method == "initialize"
            and session_id
            and isinstance(resp, dict)
            and isinstance(resp.get("result"), dict)
        ):
            meta = resp["result"].setdefault("_meta", {})
            if isinstance(meta, dict):
                meta["session_id"] = session_id
                if resume_token:
                    meta["resume_token"] = resume_token
                if resumed is not None:
                    meta["resumed"] = bool(resumed)
        return resp

    def server_close(self) -> None:
        try:
            self.a.bus.unsubscribe(self._bus_token)
        except Exception:  # noqa: BLE001
            pass
        try:
            super().server_close()
        finally:
            try:
                self.mcp.service.close()
            except Exception:  # noqa: BLE001
                pass
            for p in (self.sock_path, self.pid_path):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass


def serve_stdio_proxy(
    sock_path: Path,
    *,
    stdin=None,
    stdout=None,
    fallback_factory=None,
) -> None:
    """Forward stdio JSON-RPC messages to a running local daemon, with automatic fallback."""
    in_stream = stdin or sys.stdin
    out_stream = stdout or sys.stdout
    sock: socket.socket | None = None
    sock_r = None
    fallback = None
    last_resume_token: str | None = None
    last_init_params: dict[str, Any] = {"protocolVersion": "2025-06-18"}

    def _capture_resume_token(reply_line: str) -> None:
        nonlocal last_resume_token
        try:
            parsed = json.loads(reply_line)
        except ValueError:
            return
        meta = (
            ((parsed.get("result") or {}).get("_meta") or {})
            if isinstance(parsed, dict)
            else {}
        )
        tok = meta.get("resume_token") if isinstance(meta, dict) else None
        if isinstance(tok, str) and tok.startswith("rt_"):
            last_resume_token = tok

    def _reconnect_and_resume() -> bool:
        nonlocal last_resume_token
        if not _connect() or sock is None or sock_r is None:
            return False
        if last_resume_token:
            tok = last_resume_token
            last_resume_token = None
            resume_req = {
                "jsonrpc": "2.0",
                "id": "_proxy_resume",
                "method": "initialize",
                "params": {**last_init_params, "resume_token": tok},
            }
            try:
                sock.sendall(
                    (json.dumps(resume_req, ensure_ascii=False) + "\n").encode("utf-8")
                )
                reply = sock_r.readline()
                if reply:
                    _capture_resume_token(reply)
            except OSError:
                _close_sock()
                return False
        return True

    def _connect() -> bool:
        nonlocal sock, sock_r
        _close_sock()
        s: socket.socket | None = None
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(str(sock_path))
            sock = s
            sock_r = s.makefile("r", encoding="utf-8", errors="replace")
            return True
        except OSError:
            if s is not None and sock is None:
                try:
                    s.close()
                except OSError:
                    pass
            _close_sock()
            return False

    def _close_sock() -> None:
        nonlocal sock, sock_r
        if sock_r is not None:
            try:
                sock_r.close()
            except OSError:
                pass
            sock_r = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
            sock = None

    def _fallback_handle(msg: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal fallback
        if fallback is None and fallback_factory is not None:
            fallback = fallback_factory()
        if fallback is None:
            return {
                "jsonrpc": "2.0",
                "id": msg.get("id"),
                "error": {"code": -32603, "message": "daemon unreachable"},
            }
        return fallback.handle(msg)

    connected = _connect()
    try:
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                out_stream.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": "parse error"},
                        }
                    )
                    + "\n"
                )
                out_stream.flush()
                continue

            is_notification = isinstance(msg, dict) and msg.get("id") is None
            method = msg.get("method", "") if isinstance(msg, dict) else ""
            if (
                isinstance(msg, dict)
                and isinstance(msg.get("params"), dict)
                and "resume_token" in msg["params"]
            ):
                cleaned = dict(msg["params"])
                cleaned.pop("resume_token", None)
                msg = {**msg, "params": cleaned}
                line = json.dumps(msg, ensure_ascii=False)
            if (
                method == "initialize"
                and isinstance(msg, dict)
                and isinstance(msg.get("params"), dict)
            ):
                last_init_params = {
                    k: v for k, v in msg["params"].items() if k != "resume_token"
                }
            if connected and sock is not None and sock_r is not None:
                sent = False
                try:
                    sock.sendall((line + "\n").encode("utf-8"))
                    sent = True
                    if is_notification:
                        continue
                    reply = sock_r.readline()
                    if reply:
                        if method == "initialize":
                            _capture_resume_token(reply)
                        out_stream.write(
                            reply if reply.endswith("\n") else reply + "\n"
                        )
                        out_stream.flush()
                        continue
                except OSError:
                    pass
                # Never re-execute a mutating tool call whose request already hit the socket (guild M1 §8.6).
                if sent and method == "tools/call":
                    connected = _reconnect_and_resume()
                    out_stream.write(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": msg.get("id"),
                                "error": {
                                    "code": -32000,
                                    "message": "daemon disconnected mid-call; outcome unknown",
                                },
                            }
                        )
                        + "\n"
                    )
                    out_stream.flush()
                    continue
                # One reconnect attempt in case the daemon restarted between turns.
                connected = _reconnect_and_resume()
                if connected and sock is not None and sock_r is not None:
                    try:
                        sock.sendall((line + "\n").encode("utf-8"))
                        if is_notification:
                            continue
                        reply = sock_r.readline()
                        if reply:
                            if method == "initialize":
                                _capture_resume_token(reply)
                            out_stream.write(
                                reply if reply.endswith("\n") else reply + "\n"
                            )
                            out_stream.flush()
                            continue
                    except OSError:
                        connected = False

            # Fallback to local in-process MCPServer so the CLI session stays alive.
            resp = _fallback_handle(msg)
            if resp is not None:
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
    finally:
        _close_sock()
        if fallback is not None and hasattr(fallback, "service"):
            try:
                fallback.service.close()
            except Exception:  # noqa: BLE001
                pass
