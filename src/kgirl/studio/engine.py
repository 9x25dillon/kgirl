"""Studio functions behind the unified kgirl UI: engines, Council v2, vaults, eval gates, checks, output archive.

Stdlib only and free of HTTP-server code: the console (`kgirl.harness.console.server`) routes
`/api/studio/*` here and runs the slow calls as console jobs, so they stream, can be cancelled and land in
the durable job ledger like everything else.

Guarantees kept from the first Studio:
  - vault access is read-only, limited to the configured roots, and refuses secrets by path AND by content;
  - checks come from a fixed allow-list, never from the browser;
  - no invented metrics: every number is read from a live service, nvidia-smi, /proc or a JSON artifact.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator

from ..access_rules import restricted_name, restricted_path
from ..harness.atlas.secrets import secret_reason
from ..harness.console.store import shield_text

VERSION = "2026.12.24"

QWEN4_URL = os.environ.get("KGIRL_QWEN4_URL", "http://127.0.0.1:8082")
COUNCIL_URL = os.environ.get("KGIRL_COUNCIL_URL", "http://127.0.0.1:8091")
OLLAMA_URL = os.environ.get("KGIRL_OLLAMA_URL", "http://127.0.0.1:11434")


def _repo_root() -> Path:
    """The source checkout the checks and build artifacts belong to. An installed copy has no checkout around
    it, so it falls back to KGIRL_STUDIO_REPO or the production worktree."""
    override = os.environ.get("KGIRL_STUDIO_REPO")
    if override:
        return Path(override).expanduser()
    here = Path(__file__).resolve().parents[3]
    if (here / "pyproject.toml").is_file():
        return here
    return Path("~/work/kgirl-production-20261224").expanduser()


REPO_ROOT = _repo_root()
QWEN4_ROOT = Path(os.environ.get("KGIRL_QWEN4_ROOT") or "~/Qwen4").expanduser()
AUDIT_PY = Path("~/work/kgirl-council-audit/research/resonant_council/audit.py").expanduser()
SOAK_JSON = QWEN4_ROOT / "runs" / "stress_test_2h" / "summary.json"
_MEDIA = Path("/run/media") / Path.home().name

VAULT_ROOTS: dict[str, Path] = {
    "ssd_vault": _MEDIA / "ccd3ddda-f7a4-4e1a-a0a7-da4c82b05fc6" / "@kgirl-vault",
    "hdd_vault": _MEDIA / "e8b2e189-7502-42dc-a330-ce770a1db5ee" / "kgirl-vault",
    "kgirl_build": REPO_ROOT,
    "qwen4_lab": QWEN4_ROOT,
    "worktrees": Path("~/WORK(kgirl)").expanduser(),
}

# `.env` must match at any depth: the first Studio anchored it to the start of an absolute path, so a nested
# .env file was hidden from search but could still be read by path.
SECRET_PATH_RE = re.compile(
    r"((^|/)\.env|(^|/)\.ssh(/|$)|(^|/)\.gnupg(/|$)|wallet|credential|oauth|private|tithe|kgirl-teach|"
    r"id_rsa|id_ed25519|secret)", re.I)
MAX_PREVIEW_BYTES = 512_000


class UpstreamError(RuntimeError):
    """A local model service refused the call or is not running."""


# ---------------------------------------------------------------- output archive

def history_file() -> Path:
    base = os.environ.get("KGIRL_STUDIO_DATA")
    return (Path(base) if base else Path.home() / ".local" / "share" / "kgirl-studio") / "outputs.jsonl"


_archive_lock = threading.Lock()


def record_output(kind: str, title: str, content: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Append one output to the user's local archive. `saved` is False when the disk refused it."""
    rec: dict[str, Any] = {
        "id": hashlib.sha1(f"{time.time_ns()}-{kind}-{title}".encode()).hexdigest()[:12],
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kind": re.sub(r"[^a-z0-9_]", "_", kind.lower())[:32] or "note",
        "title": shield_text(title)[:160],
        "content": shield_text(content),
        "meta": meta or {},
    }
    path = history_file()
    try:
        with _archive_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        return {**rec, "saved": False}
    return {**rec, "saved": True}


def load_history(limit: int = 200, kind: str = "", query: str = "") -> dict[str, Any]:
    path = history_file()
    limit = max(1, min(1000, limit))
    want, needle = kind.strip().lower(), query.strip().lower()
    items: list[dict[str, Any]] = []
    kinds: dict[str, int] = {}
    total = 0
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        lines = []
    for line in reversed(lines):
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        total += 1
        k = str(obj.get("kind", "note")).lower()
        kinds[k] = kinds.get(k, 0) + 1
        if want and want != "all" and k != want:
            continue
        if needle and needle not in f"{obj.get('title', '')}\n{obj.get('content', '')}".lower():
            continue
        if len(items) < limit:
            items.append(obj)
    return {"archive_path": str(path), "total": total, "kinds": kinds, "items": items}


# ---------------------------------------------------------------- local services

def http_json(url: str, body: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            obj = json.loads(r.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        raise UpstreamError(f"{url} answered {exc.code}: {exc.read().decode('utf-8', 'replace')[:400]}") from exc
    except (OSError, ValueError) as exc:
        raise UpstreamError(f"{url} is not answering ({exc})") from exc
    return obj if isinstance(obj, dict) else {"data": obj}


def _probe(url: str) -> dict[str, Any] | None:
    try:
        return http_json(url, timeout=1.5)
    except UpstreamError:
        return None


def _gpu() -> dict[str, Any]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True)
        name, used, free, total, temp, util = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
        return {"available": True, "name": name, "vram_used_mib": float(used), "vram_free_mib": float(free),
                "vram_total_mib": float(total), "temp_c": float(temp), "util_pct": float(util)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {"available": False}


def telemetry() -> dict[str, Any]:
    ram = {"used_gb": None, "total_gb": None}
    try:
        info = {k: int(v.split()[0]) for k, v in
                (ln.split(":", 1) for ln in Path("/proc/meminfo").read_text().splitlines())}
        ram = {"used_gb": round((info["MemTotal"] - info["MemAvailable"]) / 1048576, 2),
               "total_gb": round(info["MemTotal"] / 1048576, 2)}
    except (OSError, KeyError, ValueError, IndexError):
        pass
    disks = {}
    for label, p in (("root", Path("/")), ("ssd_vault", VAULT_ROOTS["ssd_vault"]),
                     ("hdd_vault", VAULT_ROOTS["hdd_vault"])):
        try:
            u = shutil.disk_usage(p)
            disks[label] = {"mounted": True, "used_gb": round(u.used / 1e9, 1), "total_gb": round(u.total / 1e9, 1)}
        except OSError:
            disks[label] = {"mounted": False}
    return {"gpu": _gpu(), "ram": ram, "disks": disks}


_overview_lock = threading.Lock()
_overview_cache: tuple[float, dict[str, Any]] | None = None


def overview(max_age: float = 2.0) -> dict[str, Any]:
    """Telemetry plus service health. Cached briefly so several open tabs do not multiply the probes."""
    global _overview_cache
    with _overview_lock:
        if _overview_cache and time.monotonic() - _overview_cache[0] < max_age:
            return _overview_cache[1]
        with ThreadPoolExecutor(4) as ex:
            tele = ex.submit(telemetry)
            qwen = ex.submit(_probe, f"{QWEN4_URL}/health")
            council = ex.submit(_probe, f"{COUNCIL_URL}/health")
            ollama = ex.submit(_probe, f"{OLLAMA_URL}/api/tags")
            q, c, o = qwen.result(), council.result(), ollama.result()
            out = {
                "version": VERSION,
                "telemetry": tele.result(),
                "services": {
                    "qwen4": {"up": q is not None, "url": QWEN4_URL},
                    "council": {"up": c is not None, "url": COUNCIL_URL, "data": c},
                    "ollama": {"up": o is not None, "url": OLLAMA_URL,
                               "models": sorted(m["name"] for m in (o or {}).get("models", []) if m.get("name"))},
                },
                "tools": sorted(safe_tools()),
            }
        _overview_cache = (time.monotonic(), out)
        return out


# ---------------------------------------------------------------- engines (streaming chat)

def _stream_lines(url: str, body: dict[str, Any], timeout: float = 300.0) -> Iterator[str]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    yield line
    except urllib.error.HTTPError as exc:
        raise UpstreamError(f"{url} answered {exc.code}: {exc.read().decode('utf-8', 'replace')[:400]}") from exc
    except OSError as exc:
        raise UpstreamError(f"{url} is not answering ({exc})") from exc


def clean_messages(prompt: str, system: str = "", history: Any = None) -> list[dict[str, str]]:
    """System prompt, up to 24 earlier turns, then the prompt. Only user and assistant turns are accepted."""
    msgs = [{"role": "system", "content": system}] if system.strip() else []
    for t in (history if isinstance(history, list) else [])[-24:]:
        if isinstance(t, dict) and t.get("role") in ("user", "assistant") and str(t.get("content") or "").strip():
            msgs.append({"role": t["role"], "content": str(t["content"])})
    return [*msgs, {"role": "user", "content": prompt}]


def chat(b: dict[str, Any], emit: Callable[..., Any], cancelled: Callable[[], bool]) -> dict[str, Any]:
    """Stream one reply from Qwen4 (:8082) or an Ollama model. Emits `delta` and `reasoning` events."""
    prompt = str(b.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("chat needs a prompt")
    backend = str(b.get("backend") or "qwen4")
    max_tokens = max(16, min(4096, int(b.get("max_tokens") or 1024)))
    temperature = max(0.0, min(2.0, float(b.get("temperature", 0.2))))
    thinking = bool(b.get("thinking"))
    messages = clean_messages(prompt, str(b.get("system") or ""), b.get("history"))
    qwen = backend == "qwen4"
    if qwen:
        lines = _stream_lines(f"{QWEN4_URL}/v1/chat/completions", {
            "model": "qwen4", "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
            "stream": True, "chat_template_kwargs": {"enable_thinking": thinking}})
    else:
        lines = _stream_lines(f"{OLLAMA_URL}/api/chat", {
            "model": backend, "messages": messages, "stream": True,
            "options": {"temperature": temperature, "num_predict": max_tokens}})

    text: list[str] = []
    reasoning: list[str] = []
    pending = {"delta": "", "reasoning": ""}
    last_flush = t0 = time.perf_counter()
    first_token: float | None = None
    stats: dict[str, Any] = {}
    finish = ""

    def flush() -> None:
        for kind, chunk in pending.items():
            if chunk:
                emit(kind, text=chunk)
                pending[kind] = ""

    emit("status", text=f"waiting for {backend}")
    try:
        for line in lines:
            if cancelled():
                finish = "cancelled"
                break
            if qwen:
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                obj = json.loads(payload)
                choice = (obj.get("choices") or [{}])[0]
                piece = choice.get("delta") or {}
                content, thought = piece.get("content") or "", piece.get("reasoning_content") or ""
                finish = choice.get("finish_reason") or finish
                stats = obj.get("timings") or stats
            else:
                obj = json.loads(line)
                piece = obj.get("message") or {}
                content, thought = piece.get("content") or "", piece.get("thinking") or ""
                if obj.get("done"):
                    stats, finish = obj, obj.get("done_reason") or finish
            if obj.get("error"):
                raise UpstreamError(f"{backend}: {obj['error']}")
            if content or thought:
                if first_token is None:
                    first_token = time.perf_counter()
                text.append(content)
                reasoning.append(thought)
                pending["delta"] += content
                pending["reasoning"] += thought
                if time.perf_counter() - last_flush > 0.06:      # one ledger row per 60 ms, not per token
                    flush()
                    last_flush = time.perf_counter()
    finally:
        lines.close()                                            # closes the socket: the server stops generating
    flush()

    def rate(n: Any, ns: Any) -> float | None:
        return round(float(n) / (float(ns) / 1e9), 2) if n and ns else None

    reply, thoughts = "".join(text), "".join(reasoning)
    metrics = {
        "ms": round((time.perf_counter() - t0) * 1000, 1),
        "first_token_ms": round((first_token - t0) * 1000, 1) if first_token else None,
        "decode_tps": round(stats["predicted_per_second"], 2) if stats.get("predicted_per_second")
        else rate(stats.get("eval_count"), stats.get("eval_duration")),
        "prefill_tps": round(stats["prompt_per_second"], 2) if stats.get("prompt_per_second")
        else rate(stats.get("prompt_eval_count"), stats.get("prompt_eval_duration")),
        "draft_n": stats.get("draft_n"), "draft_accepted": stats.get("draft_n_accepted"),
        "finish": finish, "max_tokens": max_tokens,
    }
    name = "qwen4:8082" if qwen else f"ollama:{backend}"
    rec = record_output("chat", f"{name} — {prompt[:80]}",
                        f"PROMPT:\n{prompt}\n\nREPLY:\n{reply}" + (f"\n\nREASONING:\n{thoughts}" if thoughts else ""),
                        {"backend": name, **metrics})
    return {"text": reply, "reasoning": thoughts, "backend": name, "metrics": metrics,
            "archive_id": rec["id"], "archived": rec["saved"]}


# ---------------------------------------------------------------- Council v2

def council_swap(b: dict[str, Any]) -> dict[str, Any]:
    body: dict[str, Any] = {"voice": str(b.get("voice") or "blend")}
    if b.get("blend") is not None:
        body["blend"] = {str(k): max(0.0, min(1.0, float(v))) for k, v in dict(b["blend"]).items()}
    resp = http_json(f"{COUNCIL_URL}/swap", body, timeout=15)
    record_output("council_swap", f"swap to {resp.get('active', body['voice'])}", json.dumps(resp, indent=2))
    return resp


def council_route(b: dict[str, Any]) -> dict[str, Any]:
    prompt = str(b.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("route needs a prompt")
    resp = http_json(f"{COUNCIL_URL}/route", {"prompt": prompt, "use_qwen4": bool(b.get("use_qwen4"))}, timeout=60)
    record_output("council_route", prompt[:80], f"PROMPT:\n{prompt}\n\nROUTE:\n{json.dumps(resp, indent=2)}")
    return resp


def council_session(b: dict[str, Any]) -> dict[str, Any]:
    """One cooperative training session of the live voice bank. This changes the council's LoRA weights."""
    body = {"steps_per_voice": max(1, min(200, int(b.get("steps_per_voice") or 36))),
            "kd_weight": max(0.0, min(1.0, float(b.get("kd_weight", 0.25))))}
    resp = http_json(f"{COUNCIL_URL}/session", body, timeout=300)
    record_output("council_session", "cooperative session", json.dumps(resp, indent=2), body)
    return resp


# ---------------------------------------------------------------- vaults (read-only)

def vaults() -> list[dict[str, Any]]:
    rows = []
    for key, root in VAULT_ROOTS.items():
        try:
            names = sorted(p.name for p in root.iterdir() if not restricted_name(p.name) and not secret_reason(p.name, "") and not SECRET_PATH_RE.search(p.name))
            rows.append({"id": key, "path": str(root), "mounted": True, "entries": names[:40], "count": len(names)})
        except OSError:
            rows.append({"id": key, "path": str(root), "mounted": False, "entries": [], "count": 0})
    return rows


def vault_search(vault: str, query: str, limit: int = 80) -> dict[str, Any]:
    root = VAULT_ROOTS.get(vault)
    if root is None:
        raise ValueError(f"unknown vault {vault!r}")
    if not root.is_dir():
        raise ValueError(f"{vault} is not mounted ({root})")
    needle = query.strip().lower()
    if not needle:
        raise ValueError("vault search needs text (use * for everything)")
    cmd = ["rg", "--files", "--max-depth", "5", "--glob", "!.git/**", "--glob", "!**/objects/**",
           "--glob", "!**/lfs/**", "--glob", "!**/node_modules/**", "--glob", "!**/site-packages/**", str(root)]
    hits, timed_out = [], False
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace")
    timer = threading.Timer(8, proc.kill)                       # a sleeping HDD must not hang the request
    timer.start()
    try:
        for line in proc.stdout:
            rel = os.path.relpath(line.rstrip("\n"), root)
            if restricted_name(rel) or secret_reason(rel, "") or SECRET_PATH_RE.search(rel) or (needle != "*" and needle not in rel.lower()):
                continue
            hits.append(rel)
            if len(hits) >= limit:
                break
    finally:
        timed_out = not timer.is_alive()
        timer.cancel()
        proc.kill()
        proc.wait()
        proc.stdout.close()
    return {"vault": vault, "query": query, "count": len(hits), "capped": len(hits) >= limit,
            "timed_out": timed_out, "hits": hits}


def vault_read(vault: str, rel: str) -> dict[str, Any]:
    root = VAULT_ROOTS.get(vault)
    if root is None:
        raise ValueError(f"unknown vault {vault!r}")
    base = root.resolve()
    p = (base / rel).resolve()
    if not p.is_relative_to(base):
        raise PermissionError("that path is outside the vault")
    if restricted_name(rel) or restricted_path(p) or secret_reason(str(p), "") or SECRET_PATH_RE.search(str(p.relative_to(base))):
        raise PermissionError("blocked by the privacy filter")
    if not p.is_file():
        raise ValueError("not a regular file")
    size = p.stat().st_size
    if size > MAX_PREVIEW_BYTES:
        raise ValueError(f"file too large to preview ({size:,} bytes, limit {MAX_PREVIEW_BYTES:,})")
    raw = p.read_bytes()
    if b"\0" in raw[:4096]:
        raise ValueError("binary file: no text preview")
    text = raw.decode("utf-8", errors="replace")
    why = secret_reason(p.name, text)
    if why:
        raise PermissionError(f"blocked: the file looks like it holds a secret ({why})")
    return {"vault": vault, "path": rel, "bytes": size, "content": text}


# ---------------------------------------------------------------- eval gates and build artifacts

_sha_cache: dict[tuple[str, int, int], str] = {}


def _artifact(path: Path) -> dict[str, Any]:
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _sha_cache:
        with path.open("rb") as fh:
            _sha_cache[key] = hashlib.file_digest(fh, "sha256").hexdigest()
    return {"name": path.name, "path": str(path), "bytes": st.st_size, "mtime": st.st_mtime, "sha256": _sha_cache[key]}


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def evals() -> dict[str, Any]:
    found = {}
    for p in (QWEN4_ROOT / "runs").glob("v*_eval/summary.json"):
        ver = p.parent.name.removesuffix("_eval")
        if re.fullmatch(r"v\d+", ver) and (data := _read_json(p)) is not None:
            found[ver] = data
    council_dir = QWEN4_ROOT / "runs" / "council_v2"
    council = (_read_json(council_dir / "prod_council_v7" / "prod_council_record.json")
               or _read_json(council_dir / "prod_council_clean" / "prod_council_record.json"))
    return {"versions": dict(sorted(found.items(), key=lambda kv: int(kv[0][1:]))),
            "soak_2h": _read_json(SOAK_JSON), "council": council}


def artifacts() -> dict[str, Any]:
    dist, arch = REPO_ROOT / "dist", REPO_ROOT / "packaging" / "arch"
    files = [*dist.glob("*.whl"), *dist.glob("*.tar.gz"), *arch.glob("*.pkg.tar.zst")]
    return {"repo": str(REPO_ROOT),
            "files": sorted((_artifact(p) for p in files), key=lambda a: a["mtime"], reverse=True)}


# ---------------------------------------------------------------- allow-listed checks

def safe_tools() -> dict[str, list[str]]:
    py = sys.executable or "python3"
    tools = {
        "suite_status": [py, "-m", "kgirl.suite_status", "--check-live"],
        "test_suite_status": [py, "-m", "unittest", "tests.test_suite_status", "-v"],
        "test_audit": [py, "-m", "unittest", "tests.resonant_council.test_audit", "-v"],
        "test_council_v2": [py, str(REPO_ROOT / "research/qwen4_council_experimental/tests/test_council_v2.py"), "-v"],
        "git_status": ["git", "-c", "core.fsmonitor=false", "-C", str(REPO_ROOT), "status", "-sb"],
    }
    for p in (QWEN4_ROOT / "runs").glob("v*_eval/summary.json"):
        ver = p.parent.name.removesuffix("_eval")
        if re.fullmatch(r"v\d+", ver) and int(ver[1:]) >= 6:
            tools[f"audit_{ver}"] = [py, str(AUDIT_PY), "--evaluation", str(p), "--soak", str(SOAK_JSON)]
    return tools


def run_tool(name: str) -> dict[str, Any]:
    cmd = safe_tools().get(name)
    if cmd is None:
        raise ValueError(f"unknown check {name!r}")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "",
           "PYTHONPATH": os.pathsep.join(map(str, (REPO_ROOT / "src", REPO_ROOT,
                                                   REPO_ROOT / "research/qwen4_council_experimental")))}
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120, check=False)
    text = r.stdout[-65536:] + (f"\n--- stderr ---\n{r.stderr[-16384:]}" if r.stderr.strip() else "")
    ms = round((time.perf_counter() - t0) * 1000, 1)
    record_output("tool", f"{name} (exit {r.returncode})", text, {"tool": name, "exit_code": r.returncode, "ms": ms})
    return {"text": text, "tool": name, "exit_code": r.returncode, "ms": ms}
