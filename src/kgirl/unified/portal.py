"""Generate a self-contained, offline dark-mode Presentation Portal HTML for the kgirl ecosystem."""

from __future__ import annotations

import html
import json
import tempfile
from pathlib import Path
from typing import Any

from . import __version__
from .registry import COMPONENTS, collection_dir, live_portal_path
from .status import collect_status


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def render_portal_html(
    *,
    manifest: dict[str, Any] | None = None,
    status_snap: dict[str, Any] | None = None,
    aur_info: dict[str, Any] | None = None,
) -> str:
    man = manifest or {}
    snap = status_snap or {}
    aur = aur_info or {}

    sources = man.get("reviewed_sources") or []
    items = man.get("items") or []
    excluded = man.get("excluded") or []
    worktrees = man.get("worktrees") or []
    backups = snap.get("backups") or {}
    services = snap.get("services") or {}

    def badge(cls: str) -> str:
        c = str(cls or "INTERNAL").upper()
        tone = {
            "PUBLIC": "ok",
            "INTERNAL": "info",
            "LOCAL-ONLY": "warn",
            "CONFIDENTIAL": "crit",
            "SECRET": "crit",
        }.get(c, "info")
        return f'<span class="badge {tone}">{_esc(c)}</span>'

    source_rows = "\n".join(
        f"<tr><td class='mono'>{_esc(s.get('path'))}</td><td>{_esc(s.get('kind'))}</td>"
        f"<td>{badge(s.get('classification', 'INTERNAL'))}</td>"
        f"<td>{_esc(s.get('size_human', s.get('size', '—')))}</td>"
        f"<td>{_esc(s.get('role') or s.get('target') or '')}</td></tr>"
        for s in sources
    )

    comp_cards = "\n".join(
        f"<div class='card' data-cat='{_esc(c.category)}' data-cls='{_esc(c.classification)}'>"
        f"<div class='card-top'><strong>{_esc(c.name)}</strong>{badge(c.classification)}</div>"
        f"<div class='meta'>{_esc(c.category)}"
        + (f" · port {_esc(c.port)}" if c.port else "")
        + (f" · <span class='mono'>{_esc(c.rel_path)}</span>" if c.rel_path else "")
        + f"</div><p>{_esc(c.role)}</p>"
        + (f"<div class='cmd mono'>{_esc(c.entrypoint)}</div>" if c.entrypoint else "")
        + (f"<div class='note'>{_esc(c.notes)}</div>" if c.notes else "")
        + "</div>"
        for c in COMPONENTS
    )

    svc_rows = "\n".join(
        f"<tr><td class='mono'>{_esc(sid)}</td>"
        f"<td><span class='badge {'ok' if info.get('up') else 'muted'}'>{'UP' if info.get('up') else 'DOWN'}</span></td>"
        f"<td class='mono'>{_esc(info.get('endpoint', ''))}</td></tr>"
        for sid, info in services.items()
    )

    backup_rows = "\n".join(
        f"<tr><td class='mono'>{_esc(bid)}</td><td>{_esc(info.get('label', ''))}</td>"
        f"<td class='mono'>{_esc(info.get('device_hint', ''))}</td>"
        f"<td><span class='badge {'ok' if info.get('verification') == 'VERIFIED' else 'warn'}'>"
        f"{_esc(info.get('verification', 'UNCHECKED'))}</span></td>"
        f"<td>{_esc(info.get('free_gib', '—'))} GiB free</td>"
        f"<td class='mono'>{_esc(info.get('path', ''))}</td></tr>"
        for bid, info in backups.items()
    )

    wt_rows = "\n".join(
        f"<tr><td class='mono'>{_esc(w.get('name'))}</td><td class='mono'>{_esc(w.get('branch'))}</td>"
        f"<td class='mono'>{_esc(w.get('head'))}</td><td>{_esc(w.get('dirty_summary', ''))}</td>"
        f"<td>{_esc(w.get('date', ''))}</td></tr>"
        for w in worktrees
    )

    excl_rows = "\n".join(
        f"<tr><td class='mono'>{_esc(e.get('path'))}</td><td>{_esc(e.get('size_human', '—'))}</td>"
        f"<td>{badge(e.get('classification', 'INTERNAL'))}</td><td>{_esc(e.get('reason', ''))}</td></tr>"
        for e in excluded
    )

    items_preview = items[:120]
    item_rows = "\n".join(
        f"<tr><td class='mono'>{_esc(it.get('relative_path'))}</td>"
        f"<td>{badge(it.get('classification', 'INTERNAL'))}</td>"
        f"<td>{_esc(it.get('file_size'))}</td>"
        f"<td class='mono'>{_esc((it.get('sha256') or '')[:16])}</td>"
        f"<td>{_esc(it.get('preservation_status', ''))}</td></tr>"
        for it in items_preview
    )
    items_note = (
        f"Showing first {len(items_preview)} of {len(items)} archived manifest entries (full list in MANIFEST.json)."
        if items
        else "No MANIFEST.json entries loaded yet."
    )

    ver_esc = _esc(__version__)
    aur_status = _esc(
        aur.get(
            "status", "STAGED — awaiting owner privacy review and AUR push approval"
        )
    )
    aur_pkg = _esc(aur.get("package", "No package metadata available"))
    aur_notes = _esc(aur.get("notes", ""))

    payload_json = json.dumps(
        {
            "version": __version__,
            "sources": len(sources),
            "components": len(COMPONENTS),
            "items": len(items),
            "worktrees": len(worktrees),
            "backups": len(backups),
        },
        indent=2,
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>kgirl — Unified Collection &amp; Presentation Portal ({ver_esc})</title>
<style>
  :root {{
    --bg:#0b0e14; --panel:#121722; --panel2:#182030; --line:#243047;
    --text:#e6edf7; --muted:#97a6c2; --accent:#5ec2ff; --ok:#41d392;
    --warn:#f5b942; --crit:#ff6b7d; --info:#79a7ff;
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:14px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ padding:28px 32px 20px; border-bottom:1px solid var(--line); background:linear-gradient(120deg,#0f1624,#141d30 55%,#0e1929); }}
  h1 {{ margin:0 0 6px; font-size:26px; letter-spacing:.2px; }}
  .sub {{ color:var(--muted); margin:0; }}
  nav {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:16px; }}
  nav a {{ color:var(--accent); text-decoration:none; padding:5px 10px; border:1px solid var(--line); border-radius:999px; background:rgba(255,255,255,.02); }}
  nav a:hover {{ border-color:var(--accent); }}
  main {{ max-width:1360px; margin:0 auto; padding:24px 32px 64px; }}
  section {{ margin:28px 0; }}
  h2 {{ font-size:18px; margin:0 0 12px; border-left:3px solid var(--accent); padding-left:10px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
  .kpi .v {{ font-size:24px; font-weight:700; color:var(--accent); }}
  .kpi .l {{ color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.6px; }}
  .filters {{ display:flex; gap:8px; flex-wrap:wrap; margin-bottom:12px; }}
  .filters input, .filters select {{ background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:8px; padding:7px 10px; font:inherit; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:12px; }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; display:flex; flex-direction:column; gap:6px; }}
  .card-top {{ display:flex; justify-content:space-between; gap:8px; align-items:flex-start; }}
  .meta {{ color:var(--muted); font-size:12px; }}
  .card p {{ margin:2px 0; color:#d2dcf0; }}
  .cmd {{ background:var(--panel2); border-radius:6px; padding:5px 8px; color:var(--ok); font-size:12px; }}
  .note {{ font-size:12px; color:var(--warn); }}
  table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; font-size:13px; }}
  th {{ background:var(--panel2); color:var(--muted); font-weight:600; }}
  .mono {{ font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12px; word-break:break-all; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; font-weight:600; white-space:nowrap; }}
  .ok {{ background:rgba(65,211,146,.14); color:var(--ok); border:1px solid rgba(65,211,146,.35); }}
  .info {{ background:rgba(121,167,255,.14); color:var(--info); border:1px solid rgba(121,167,255,.35); }}
  .warn {{ background:rgba(245,185,66,.14); color:var(--warn); border:1px solid rgba(245,185,66,.35); }}
  .crit {{ background:rgba(255,107,125,.14); color:var(--crit); border:1px solid rgba(255,107,125,.35); }}
  .muted {{ background:rgba(151,166,194,.12); color:var(--muted); border:1px solid rgba(151,166,194,.3); }}
  .box {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:16px; }}
  pre {{ margin:0; white-space:pre-wrap; font-family:ui-monospace,Menlo,monospace; font-size:12px; color:#d2dcf0; }}
  footer {{ color:var(--muted); text-align:center; padding:24px; border-top:1px solid var(--line); font-size:12px; }}
  .hidden {{ display:none !important; }}
</style>
</head>
<body>
<header>
  <h1>kgirl — Unified Collection &amp; Presentation Portal</h1>
  <p class="sub">Version {ver_esc} · Offline, local-first, archive checks &amp; unified coordinator · Generated {_esc(man.get("created", "live"))}</p>
  <nav>
    <a href="#overview">Overview</a>
    <a href="#components">Modules &amp; Apps</a>
    <a href="#sources">Reviewed Paths</a>
    <a href="#services">Live Services</a>
    <a href="#packaging">Arch &amp; AUR</a>
    <a href="#backups">Backup Drives</a>
    <a href="#worktrees">Worktrees</a>
    <a href="#exclusions">Exclusions</a>
    <a href="#manifest">Manifest</a>
  </nav>
</header>
<main>
  <section id="overview">
    <h2>Overview</h2>
    <div class="kpis">
      <div class="kpi"><div class="v">{len(sources)}</div><div class="l">Reviewed Paths</div></div>
      <div class="kpi"><div class="v">{len(COMPONENTS)}</div><div class="l">Registered Modules</div></div>
      <div class="kpi"><div class="v">{len(worktrees) if worktrees else "—"}</div><div class="l">Repos / Worktrees</div></div>
      <div class="kpi"><div class="v">{len(items)}</div><div class="l">Manifest Entries</div></div>
      <div class="kpi"><div class="v">{_esc(snap.get("services_up", "—"))}/{_esc(snap.get("services_total", "—"))}</div><div class="l">Services Up</div></div>
      <div class="kpi"><div class="v">{len(backups)}</div><div class="l">Backup Drives</div></div>
    </div>
  </section>

  <section id="components">
    <h2>Unified Modules, Interfaces, Safety Layers &amp; Companions</h2>
    <div class="filters">
      <input id="q" type="search" placeholder="Filter modules (name, role, path)..." oninput="filterCards()">
      <select id="cat" onchange="filterCards()">
        <option value="">All categories</option>
        <option value="interface">interface</option>
        <option value="service">service</option>
        <option value="engine">engine</option>
        <option value="safety">safety</option>
        <option value="research">research</option>
        <option value="module">module</option>
        <option value="companion">companion</option>
        <option value="archive">archive</option>
      </select>
      <select id="cls" onchange="filterCards()">
        <option value="">All classifications</option>
        <option value="PUBLIC">PUBLIC</option>
        <option value="INTERNAL">INTERNAL</option>
        <option value="LOCAL-ONLY">LOCAL-ONLY</option>
        <option value="CONFIDENTIAL">CONFIDENTIAL</option>
      </select>
    </div>
    <div class="grid" id="card-grid">{comp_cards}</div>
  </section>

  <section id="sources">
    <h2>Reviewed Source Paths</h2>
    <table>
      <thead><tr><th>Path</th><th>Type</th><th>Class</th><th>Size</th><th>Role / Target</th></tr></thead>
      <tbody>{source_rows or '<tr><td colspan="5">No local MANIFEST.json loaded.</td></tr>'}</tbody>
    </table>
  </section>

  <section id="services">
    <h2>Live Services &amp; Launchers (Read-Only Snapshot)</h2>
    <table>
      <thead><tr><th>Service</th><th>State</th><th>Endpoint</th></tr></thead>
      <tbody>{svc_rows or '<tr><td colspan="3">Run <code>kgirl-unified status</code> for live probes.</td></tr>'}</tbody>
    </table>
  </section>

  <section id="packaging">
    <h2>Arch Linux Package &amp; AUR Readiness</h2>
    <div class="box">
      <p><strong>Package name:</strong> <span class="mono">{aur_pkg}</span></p>
      <p><strong>AUR Status:</strong> {badge("LOCAL-ONLY")} {aur_status}</p>
      {(f'<p class="note">{aur_notes}</p>' if aur_notes else "")}
      <p>Keep local inventories and backup paths private. Review sources before sharing.</p>
      <pre>kgirl-unified status                # live dashboard
kgirl-unified studio                # web console
kgirl-unified flotensuation         # retro-RGB TUI
kgirl-unified portal                # regenerate/open this portal</pre>
    </div>
  </section>

  <section id="backups">
    <h2>Backup Drives</h2>
    <p>VERIFIED means every listed file matched SHA-256 when this page was generated. Run kgirl-unified status for a fresh check.</p>
    <table>
      <thead><tr><th>ID</th><th>Drive</th><th>Device</th><th>Status</th><th>Free Space</th><th>Destination</th></tr></thead>
      <tbody>{backup_rows or '<tr><td colspan="6">Configure via KGIRL_BACKUP_SSD2/HDD or MANIFEST.json.</td></tr>'}</tbody>
    </table>
  </section>

  <section id="worktrees">
    <h2>Repositories &amp; Worktrees Audited</h2>
    <table>
      <thead><tr><th>Name</th><th>Branch</th><th>HEAD</th><th>State</th><th>Last Commit</th></tr></thead>
      <tbody>{wt_rows or '<tr><td colspan="5">No worktree table loaded.</td></tr>'}</tbody>
    </table>
  </section>

  <section id="exclusions">
    <h2>Explicitly Excluded Large, Cached, or Local-Only Items</h2>
    <table>
      <thead><tr><th>Path</th><th>Size</th><th>Class</th><th>Reason</th></tr></thead>
      <tbody>{excl_rows or '<tr><td colspan="4">None recorded.</td></tr>'}</tbody>
    </table>
  </section>

  <section id="manifest">
    <h2>Archive Manifest Sample</h2>
    <p class="sub">{_esc(items_note)}</p>
    <table>
      <thead><tr><th>Relative Path</th><th>Class</th><th>Bytes</th><th>SHA-256</th><th>Status</th></tr></thead>
      <tbody>{item_rows or '<tr><td colspan="5">Generated alongside MANIFEST.json.</td></tr>'}</tbody>
    </table>
  </section>

  <section>
    <h2>Portal Metadata</h2>
    <div class="box"><pre>{_esc(payload_json)}</pre></div>
  </section>
</main>
<footer>kgirl unified collection &amp; presentation portal · local-first · zero external network assets</footer>
<script>
function filterCards() {{
  const q = document.getElementById('q').value.toLowerCase();
  const cat = document.getElementById('cat').value;
  const cls = document.getElementById('cls').value;
  for (const el of document.querySelectorAll('#card-grid .card')) {{
    const okQ = !q || el.textContent.toLowerCase().includes(q);
    const okC = !cat || el.dataset.cat === cat;
    const okL = !cls || el.dataset.cls === cls;
    el.classList.toggle('hidden', !(okQ && okC && okL));
  }}
}}
</script>
</body>
</html>
"""


def write_portal(
    out_path: Path | None = None, *, manifest_path: Path | None = None
) -> Path:
    col = collection_dir()
    dest = out_path or live_portal_path()
    if dest.is_symlink() or dest.suffix.lower() not in {".htm", ".html"}:
        raise ValueError("Choose an HTML file that is not a symbolic link")
    dest = dest.resolve()
    if any((parent / "SHA256SUMS").exists() for parent in dest.parents):
        raise ValueError("This collection is sealed. Choose an output path outside it.")
    mpath = manifest_path or (col / "MANIFEST.json")
    manifest = (
        json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else None
    )
    snap = collect_status(collection=col)
    aur_path = col / "packages" / "aur" / "STATUS.json"
    aur = (
        json.loads(aur_path.read_text(encoding="utf-8")) if aur_path.is_file() else None
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    html = render_portal_html(manifest=manifest, status_snap=snap, aur_info=aur)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=dest.parent, delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(html)
            stream.close()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return dest

