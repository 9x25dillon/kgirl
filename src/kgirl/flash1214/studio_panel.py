"""Phase 7: Isolated, token-protected sidecar hotswap Studio panel & HTTP API.

Provides a pure-stdlib WSGI-free HTTP server (``ThreadingHTTPServer``) with:
- Constant-time bearer/header token check (``X-Flash1214-Token``) on mutating POST routes.
- Live telemetry for active vessel fingerprint, ``MatrixDB`` hash-chained ledger, overlay
  lifecycle (preserving ``production_hold=True``), OMEN hardware headroom, and pinned request count.
- Safe UI-triggered atomic hotswap and rollback endpoints backed by ``StagedVesselRegistry``.

Lives inside ``kgirl.flash1214`` so ``kgirl-nexus-studio`` remains untouched at ``8303ca1``.
"""

from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import Flash1214Error
from .vessel_registry import StagedVesselRegistry


def read_memory_pressure(
    *,
    meminfo_path: str | Path = "/proc/meminfo",
    vmstat_path: str | Path = "/proc/vmstat",
    zram_stat_path: str | Path = "/sys/block/zram0/mm_stat",
    swap_floor_gib: float = 3.0,
    ram_cap_gib: float = 59.0,
) -> dict[str, Any]:
    """Read live RAM, swap, zram, and ``/proc/vmstat`` counters to flag accepted latency trade-offs."""
    mem: dict[str, int] = {}
    try:
        for line in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                mem[parts[0][:-1]] = int(parts[1])  # kB
    except OSError:
        pass

    vm: dict[str, int] = {}
    try:
        for line in Path(vmstat_path).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in ("pswpin", "pswpout", "pgfault", "pgmajfault", "oom_kill"):
                vm[parts[0]] = int(parts[1])
    except OSError:
        pass

    zram_ratio: float | None = None
    try:
        cols = Path(zram_stat_path).read_text(encoding="utf-8").split()
        if len(cols) >= 2:
            orig_b, compr_b = int(cols[0]), int(cols[1])
            if compr_b > 0:
                zram_ratio = round(orig_b / compr_b, 2)
    except (OSError, ValueError):
        pass

    gib_div = 1024.0 * 1024.0
    total_gib = round(mem.get("MemTotal", 0) / gib_div, 2)
    avail_gib = round(mem.get("MemAvailable", 0) / gib_div, 2)
    used_gib = round(max(0.0, total_gib - avail_gib), 2)
    swap_total_gib = round(mem.get("SwapTotal", 0) / gib_div, 2)
    swap_free_gib = round(mem.get("SwapFree", 0) / gib_div, 2)
    swap_used_gib = round(max(0.0, swap_total_gib - swap_free_gib), 2)
    swap_used_pct = round((swap_used_gib / swap_total_gib) * 100.0, 2) if swap_total_gib > 0 else 0.0

    if swap_total_gib > 0 and swap_free_gib <= swap_floor_gib:
        level = "critical_swap_floor"
    elif used_gib >= ram_cap_gib or swap_used_pct >= 50.0:
        level = "high_memory_pressure"
    elif swap_used_pct >= 10.0 or used_gib >= 48.0:
        level = "elevated_swap"
    else:
        level = "normal"

    return {
        "physical_capacity_gb": 64,
        "memory_type": "DDR4-3200",
        "os_visible_gib": total_gib,
        "used_gib": used_gib,
        "available_gib": avail_gib,
        "ram_cap_gib": ram_cap_gib,
        "swap_total_gib": swap_total_gib,
        "swap_used_gib": swap_used_gib,
        "swap_free_gib": swap_free_gib,
        "swap_floor_gib": swap_floor_gib,
        "swap_used_pct": swap_used_pct,
        "zram_compression_ratio": zram_ratio,
        "vmstat": vm,
        "pressure_level": level,
        "accepted_latency_tradeoff": level != "normal",
    }

PANEL_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>kgirl Flash-1214 Sidecar Hotswap Panel</title>
<style>
  body { font-family: system-ui, sans-serif; background: #0f1117; color: #e6edf3; margin: 24px; }
  h1 { font-size: 1.25rem; margin: 0 0 12px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 14px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.78rem; font-weight: 600; }
  .ok { background: #1f4d2e; color: #7ee787; }
  .hold { background: #4d3800; color: #f2cc60; }
  code { color: #79c0ff; font-size: 0.85rem; }
  button { background: #238636; color: #fff; border: 0; border-radius: 6px; padding: 8px 12px; cursor: pointer; margin-right: 8px; }
  button.alt { background: #30363d; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 0.82rem; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #21262d; }
</style>
</head>
<body>
<h1>Flash-1214 Sidecar Hotswap — Isolated Telemetry</h1>
<div class="grid">
  <div class="card">
    <div><strong>Active Vessel</strong> <span id="ledgerBadge" class="badge ok">checking…</span></div>
    <p>ID: <code id="vesselId">—</code></p>
    <p>Fingerprint: <code id="vesselFp">—</code></p>
    <p>Translation Map: <code id="txVer">—</code></p>
    <p>Overlay Policy: <span class="badge hold">production_hold=true</span></p>
  </div>
  <div class="card">
    <div><strong>HP OMEN Obelisk 875-1xxx</strong> <span id="memBadge" class="badge ok">normal</span></div>
    <p>CPU: <code>i9-9900K (8C/16T)</code></p>
    <p>RAM: <code id="memInfo">64 GB DDR4-3200 (62.66 GiB OS-visible, cap 59 GiB)</code></p>
    <p>Swap/zram: <code id="swapInfo">—</code></p>
    <p>GPU: <code>RTX 2080 SUPER 8 GiB</code> · In-flight: <code id="inflight">0</code></p>
  </div>
</div>
<div class="card" style="margin-top:16px">
  <strong>Controls</strong>
  <div style="margin-top:10px">
    <button onclick="doSwap('flash1214-sidecars')">Swap → flash1214-sidecars</button>
    <button class="alt" onclick="doSwap('qwen4-anchor')">Swap → qwen4-anchor</button>
    <button class="alt" onclick="doRollback()">Rollback</button>
  </div>
  <p id="msg" style="color:#8b949e;margin-bottom:0"></p>
</div>
<div class="card" style="margin-top:16px">
  <strong>MatrixDB Hash-Chained Ledger</strong>
  <table><thead><tr><th>Seq</th><th>Event</th><th>Hash</th></tr></thead><tbody id="ledger"></tbody></table>
</div>
<script>
const TOKEN = "__FLASH_TOKEN__";
async function refresh() {
  const [st, ld] = await Promise.all([
    fetch('/api/flash1214/status').then(r => r.json()),
    fetch('/api/flash1214/ledger').then(r => r.json()),
  ]);
  document.getElementById('vesselId').textContent = st.active_vessel_id || 'none';
  document.getElementById('vesselFp').textContent = (st.active_fingerprint || '').slice(0, 16) || '—';
  document.getElementById('txVer').textContent = st.translation_map_version || '—';
  document.getElementById('inflight').textContent = String(st.in_flight_count);
  if (st.memory_pressure) {
    const mp = st.memory_pressure;
    document.getElementById('memInfo').textContent = `64 GB DDR4-3200 (${mp.used_gib}/${mp.os_visible_gib} GiB, cap ${mp.ram_cap_gib})`;
    document.getElementById('swapInfo').textContent = `${mp.swap_used_gib}/${mp.swap_total_gib} GiB (${mp.swap_used_pct}%, zram ${mp.zram_compression_ratio || 'n/a'}x)`;
    const mb = document.getElementById('memBadge');
    mb.textContent = mp.accepted_latency_tradeoff ? `${mp.pressure_level} (latency tradeoff)` : 'normal';
    mb.className = 'badge ' + (mp.accepted_latency_tradeoff ? 'hold' : 'ok');
  }
  const b = document.getElementById('ledgerBadge');
  b.textContent = ld.verified ? `ledger OK (${ld.length})` : 'ledger FAIL';
  b.className = 'badge ' + (ld.verified ? 'ok' : 'hold');
  document.getElementById('ledger').innerHTML = ld.events.map(
    e => `<tr><td>${e.seq}</td><td>${e.event}</td><td><code>${e.hash.slice(0,16)}</code></td></tr>`
  ).join('');
}
async function doSwap(targetId) {
  const r = await fetch('/api/flash1214/swap', {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-Flash1214-Token': TOKEN},
    body: JSON.stringify({target_vessel_id: targetId, operation_id: 'ui-' + Date.now()}),
  });
  const d = await r.json();
  document.getElementById('msg').textContent = JSON.stringify(d);
  await refresh();
}
async function doRollback() {
  const r = await fetch('/api/flash1214/rollback', {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-Flash1214-Token': TOKEN},
    body: JSON.stringify({operation_id: 'ui-rb-' + Date.now()}),
  });
  const d = await r.json();
  document.getElementById('msg').textContent = JSON.stringify(d);
  await refresh();
}
refresh();
setInterval(refresh, 2500);
</script>
</body>
</html>
"""


class StudioPanelServer:
    """Isolated localhost HTTP server wrapping ``StagedVesselRegistry`` for UI-driven hotswap."""

    def __init__(
        self,
        registry: StagedVesselRegistry,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        auth_token: str | None = None,
        hardware_profile: dict[str, Any] | None = None,
    ):
        self.registry = registry
        self.auth_token = auth_token or secrets.token_hex(16)
        self.hardware_profile = hardware_profile or {
            "chassis": "OMEN by HP Obelisk Desktop 875-1xxx",
            "cpu": "Intel Core i9-9900K (8C/16T)",
            "physical_ram_gb": 64,
            "memory_type": "DDR4-3200",
            "os_visible_gib": 62.66,
            "ram_cap_gib": 59.0,
            "swap_floor_gib": 3.0,
            "gpu": "RTX 2080 SUPER (8 GiB VRAM)",
        }
        self._last_pressure_alert_ts = 0.0
        panel = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:  # noqa: ARG002
                return

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, sort_keys=True).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self) -> bool:
                supplied = self.headers.get("X-Flash1214-Token", "")
                return bool(supplied) and hmac.compare_digest(supplied, panel.auth_token)

            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path == "/health":
                    self._send_json(200, {"status": "ok", "app": "flash1214-studio-panel"})
                    return
                if path == "/":
                    html = PANEL_HTML.replace("__FLASH_TOKEN__", panel.auth_token).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return
                if path == "/api/flash1214/status":
                    mp = read_memory_pressure()
                    now = time.monotonic()
                    if mp["accepted_latency_tradeoff"] and (now - panel._last_pressure_alert_ts) >= 60.0:
                        panel._last_pressure_alert_ts = now
                        panel.registry._append_event(
                            "memory_pressure_alert",
                            {
                                "pressure_level": mp["pressure_level"],
                                "used_gib": mp["used_gib"],
                                "swap_used_pct": mp["swap_used_pct"],
                                "oom_kill": mp["vmstat"].get("oom_kill", 0),
                                "accepted_latency_tradeoff": True,
                            },
                        )
                    active = panel.registry.active_manifest()
                    with panel.registry._lock:
                        vessels = [
                            {
                                "vessel_id": m.vessel_id,
                                "fingerprint": m.fingerprint(),
                                "translation_map_version": m.translation_map_version,
                                "overlay_count": len(m.overlays),
                            }
                            for m in panel.registry._manifests.values()
                        ]
                        inflight = len(panel.registry._in_flight)
                    self._send_json(
                        200,
                        {
                            "active_vessel_id": active.vessel_id if active else None,
                            "active_fingerprint": active.fingerprint() if active else None,
                            "translation_map_version": active.translation_map_version if active else None,
                            "production_hold": True,
                            "in_flight_count": inflight,
                            "staged_vessels": vessels,
                            "hardware_profile": panel.hardware_profile,
                            "memory_pressure": mp,
                        },
                    )
                    return
                if path == "/api/flash1214/ledger":
                    detail = panel.registry.verify_ledger_detail()
                    events = [
                        {"seq": ev.seq, "event": ev.event, "hash": ev.hash, "payload": ev.payload}
                        for ev in panel.registry._db.events(panel.registry.ENTITY_NAME)[-30:]
                    ]
                    self._send_json(
                        200,
                        {
                            "verified": bool(detail["ok"]),
                            "length": int(detail["length"]),
                            "head": detail["head"],
                            "events": events,
                        },
                    )
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                if not self._authorized():
                    self._send_json(403, {"error": "forbidden: missing or invalid X-Flash1214-Token"})
                    return
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except ValueError:
                    self._send_json(400, {"error": "invalid_json"})
                    return

                try:
                    if path == "/api/flash1214/swap":
                        op_id = str(data.get("operation_id") or "")
                        target_fp = data.get("target_fingerprint")
                        target_vid = data.get("target_vessel_id")
                        if not op_id:
                            self._send_json(400, {"error": "operation_id required"})
                            return
                        if not target_fp and target_vid:
                            with panel.registry._lock:
                                match = next(
                                    (fp for fp, m in panel.registry._manifests.items() if m.vessel_id == target_vid),
                                    None,
                                )
                            if match is None:
                                self._send_json(404, {"error": f"vessel_id {target_vid!r} not staged"})
                                return
                            target_fp = match
                        if not target_fp:
                            self._send_json(400, {"error": "target_fingerprint or target_vessel_id required"})
                            return
                        res = panel.registry.drain_and_swap(op_id, str(target_fp), drain_timeout_s=5.0)
                        self._send_json(
                            200,
                            {
                                "operation_id": res.operation_id,
                                "status": res.status,
                                "prior_fingerprint": res.prior_fingerprint,
                                "active_fingerprint": res.active_fingerprint,
                                "total_interruption_ms": round(res.total_interruption_ms, 3),
                                "ledger_head": res.ledger_head,
                            },
                        )
                        return
                    if path == "/api/flash1214/rollback":
                        op_id = str(data.get("operation_id") or "")
                        if not op_id:
                            self._send_json(400, {"error": "operation_id required"})
                            return
                        res = panel.registry.rollback(op_id, data.get("target_fingerprint"))
                        self._send_json(
                            200,
                            {
                                "operation_id": res.operation_id,
                                "status": res.status,
                                "active_fingerprint": res.active_fingerprint,
                                "ledger_head": res.ledger_head,
                            },
                        )
                        return
                except Flash1214Error as exc:
                    self._send_json(409, {"error": type(exc).__name__, "detail": str(exc)})
                    return
                self._send_json(404, {"error": "not_found"})

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self.host, self.port = self._httpd.server_address
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=3)
