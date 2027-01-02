"""Unified local runtime bridge for the current RTX 2080 SUPER (8 GB VRAM / 62 GB RAM) host.

Connects the pieces that work smoothly together right now with zero new installs:
- **FboY** base-3 corner addressing (execution / modelling / observation).
- **SoBinLex-AI** honest feed-state provenance envelope, explicit-intent context mode
  transactions, model-free world packet, and least-privilege capability surfaces.
- **Flash-1214 Working Form** (read-only snapshot from ``docs/flash1214/working_form``;
  missing 901 GiB core blobs stay honestly reported as ``off`` / ``unavailable``).
- **Local Ollama** (``127.0.0.1:11434``) with VRAM-aware automatic model selection so
  requests stay responsive without starving the desktop or live services.

Read-only with respect to ``~/.kgirl``, ``:8082``, ``:8091``, ``:8765``, ``:8770``, and
``:8790``. Pure Python stdlib (no ``torch`` import, no external PRNG, no network outside
localhost).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .addressing import Address
from .self_model import ObservationOperatorP, SelfModel
from .sobinlex import (
    ContextModeCoordinator,
    EntityContextStore,
    build_fboy_world_packet,
    feed_provenance_envelope,
    layer_snapshot,
    provenance_line,
    provenance_tag,
)
from .sobinlex_catalog import compose_fboy_catalog

OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_VRAM_MARGIN_MIB = 600.0
GPU_THERMAL_ALERT_C = 95.0

KNOWN_SERVICES: tuple[tuple[str, str, int, bool], ...] = (
    ("ollama", "Ollama Local LLM", 11434, True),
    ("nexus_studio", "Nexus Studio UI", 8765, True),
    ("kgirl_studio", "kgirl Studio UI", 8770, True),
    ("council_v2", "Council v2 (CPU TA-ULS)", 8091, True),
    ("lanchat", "LAN Chat", 8790, False),
    ("qwen4_8082", "Qwen4 35B (:8082, optional)", 8082, False),
)

# Ordered preference lists per FboY corner mode (name, approximate resident VRAM MiB).
CORNER_MODEL_PREFERENCES: Mapping[str, tuple[tuple[str, int], ...]] = {
    "basin-execution": (
        ("qwen2.5-coder:7b", 4800),
        ("qwen2.5-coder:1.5b", 1200),
        ("qwen2.5:3b", 2200),
        ("llama3.2:3b", 2300),
    ),
    "basin-modelling": (
        ("deepseek-r1-distill-7b:latest", 4800),
        ("qwen2.5:7b", 4800),
        ("qwen2.5:3b", 2200),
        ("llama3.2:3b", 2300),
    ),
    "basin-observation": (
        ("llama3.2:3b", 2300),
        ("qwen2.5:3b", 2200),
        ("qwen2.5-coder:1.5b", 1200),
    ),
    "isolated-eval": (
        ("qwen2.5-coder:1.5b", 1200),
        ("qwen2.5:3b", 2200),
        ("llama3.2:3b", 2300),
    ),
}

MODE_ALIASES: Mapping[str, str] = {
    "execution": "basin-execution",
    "exec": "basin-execution",
    "basin-execution": "basin-execution",
    "modelling": "basin-modelling",
    "modeling": "basin-modelling",
    "model": "basin-modelling",
    "basin-modelling": "basin-modelling",
    "observation": "basin-observation",
    "obs": "basin-observation",
    "basin-observation": "basin-observation",
    "eval": "isolated-eval",
    "isolated-eval": "isolated-eval",
}

MODE_TO_ADDRESS: Mapping[str, Address] = {
    "basin-execution": Address.corner(0),
    "basin-modelling": Address.corner(1),
    "basin-observation": Address.corner(2),
    "isolated-eval": Address.from_digits((0, 1, 2)),
}

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_WORKING_FORM_DIR = REPO_ROOT / "docs" / "flash1214" / "working_form"


def normalize_mode(mode: str) -> str:
    key = mode.strip().lower()
    if key not in MODE_ALIASES:
        raise ValueError(f"unknown mode {mode!r}; expected one of execution, modelling, observation, isolated-eval")
    return MODE_ALIASES[key]


def probe_memory(meminfo_path: str | Path = "/proc/meminfo") -> dict[str, Any]:
    """Read host RAM and swap headroom from ``/proc/meminfo``."""
    vals: dict[str, int] = {}
    try:
        for line in Path(meminfo_path).read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                vals[parts[0][:-1]] = int(parts[1])
    except OSError as exc:
        return {"ok": False, "error": str(exc)}
    gib = 1024.0 * 1024.0
    return {
        "ok": True,
        "ram_total_gib": round(vals.get("MemTotal", 0) / gib, 2),
        "ram_available_gib": round(vals.get("MemAvailable", 0) / gib, 2),
        "swap_total_gib": round(vals.get("SwapTotal", 0) / gib, 2),
        "swap_free_gib": round(vals.get("SwapFree", 0) / gib, 2),
    }


def probe_gpu() -> dict[str, Any]:
    """Read live GPU memory and temperature via ``nvidia-smi`` without loading CUDA."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "error": str(exc)}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"ok": False, "error": (proc.stderr or "nvidia-smi returned no data").strip()}
    cols = [c.strip() for c in proc.stdout.strip().splitlines()[0].split(",")]
    if len(cols) < 6:
        return {"ok": False, "error": f"unexpected nvidia-smi output: {cols!r}"}
    try:
        used, free, total, temp, util = (float(cols[i]) for i in range(1, 6))
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    return {
        "ok": True,
        "name": cols[0],
        "vram_used_mib": round(used, 1),
        "vram_free_mib": round(free, 1),
        "vram_total_mib": round(total, 1),
        "temp_c": round(temp, 2),
        "utilization_pct": round(util, 1),
        "thermal_alert": temp >= GPU_THERMAL_ALERT_C,
    }


def probe_tcp_port(port: int, *, host: str = "127.0.0.1", timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def _http_get_json(url: str, *, timeout_s: float = 2.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:  # noqa: S310 (localhost only)
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: Mapping[str, Any], *, timeout_s: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310 (localhost only)
        return json.loads(resp.read().decode("utf-8"))


def probe_ollama(
    *,
    base_url: str = OLLAMA_BASE_URL,
    timeout_s: float = 2.0,
    get_json: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Query local Ollama installed models (``/api/tags``) and loaded models (``/api/ps``)."""
    fetcher = get_json or (lambda url: _http_get_json(url, timeout_s=timeout_s))
    try:
        tags = fetcher(f"{base_url.rstrip('/')}/api/tags")
        ps = fetcher(f"{base_url.rstrip('/')}/api/ps")
    except (OSError, ValueError, urllib.error.URLError) as exc:
        return {"ok": False, "error": str(exc), "models": [], "loaded": []}
    models = [
        {
            "name": str(m.get("name") or ""),
            "size_bytes": int(m.get("size") or 0),
        }
        for m in (tags.get("models") or ())
        if m.get("name")
    ]
    loaded = [
        {
            "name": str(m.get("name") or ""),
            "size_vram_bytes": int(m.get("size_vram") or 0),
            "context_length": m.get("context_length"),
        }
        for m in (ps.get("models") or ())
        if m.get("name")
    ]
    return {"ok": True, "models": models, "loaded": loaded}


def load_working_form_status(working_form_dir: Path = DEFAULT_WORKING_FORM_DIR) -> dict[str, Any]:
    """Read-only check of the preserved Flash-1214 working form snapshot & adapter hash."""
    comp_path = working_form_dir / "completion.json"
    if not comp_path.is_file():
        return {"present": False, "error": f"missing {comp_path}"}
    try:
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"present": False, "error": str(exc)}
    adapter_path = working_form_dir / "artifacts" / "dspark_lora_delta.npz"
    adapter_sha = None
    adapter_verified = False
    expected_sha = (comp.get("working_weights") or {}).get("artifact_sha256")
    if adapter_path.is_file():
        adapter_sha = hashlib.sha256(adapter_path.read_bytes()).hexdigest()
        adapter_verified = bool(expected_sha and adapter_sha == expected_sha)
    upstream = comp.get("upstream_blobs") or {}
    integ = comp.get("integration_status") or {}
    return {
        "present": True,
        "active_vessel_id": integ.get("active_vessel_id"),
        "production_hold": bool(integ.get("production_hold", True)),
        "adapter_sha256": adapter_sha,
        "adapter_sha256_verified": adapter_verified,
        "upstream_present_count": int(upstream.get("present_count", 0)),
        "upstream_missing_count": int(upstream.get("missing_count", 0)),
        "inference_status": comp.get("inference_status"),
    }


def select_model_for_mode(
    mode: str,
    *,
    installed_models: Sequence[str],
    loaded_models: Sequence[str] = (),
    vram_free_mib: float | None = None,
    override_model: str | None = None,
    margin_mib: float = DEFAULT_VRAM_MARGIN_MIB,
) -> dict[str, Any]:
    """Choose the best installed Ollama model that fits cleanly on this GPU."""
    canonical_mode = normalize_mode(mode)
    installed = list(installed_models)
    installed_set = set(installed)
    loaded_set = set(loaded_models)

    if override_model:
        return {
            "mode": canonical_mode,
            "model": override_model,
            "installed": override_model in installed_set,
            "reason": "explicit_override",
        }

    budget_mib = (float(vram_free_mib) - margin_mib) if vram_free_mib is not None else None
    prefs = CORNER_MODEL_PREFERENCES[canonical_mode]

    # Prefer an already-loaded compatible model first to avoid cold-swap latency.
    for name, _est_mib in prefs:
        if name in loaded_set and name in installed_set:
            return {
                "mode": canonical_mode,
                "model": name,
                "installed": True,
                "already_loaded": True,
                "reason": "already_loaded_on_gpu",
            }

    # Next pick the highest-capability installed model within the live VRAM budget.
    for name, est_mib in prefs:
        if name not in installed_set:
            continue
        if budget_mib is None or est_mib <= budget_mib:
            return {
                "mode": canonical_mode,
                "model": name,
                "installed": True,
                "already_loaded": False,
                "est_vram_mib": est_mib,
                "vram_budget_mib": round(budget_mib, 1) if budget_mib is not None else None,
                "reason": "best_fit_for_vram_budget",
            }

    # If VRAM is tight, fall back to the smallest preferred installed model (partial offload ok).
    for name, est_mib in reversed(prefs):
        if name in installed_set:
            return {
                "mode": canonical_mode,
                "model": name,
                "installed": True,
                "already_loaded": False,
                "est_vram_mib": est_mib,
                "vram_budget_mib": round(budget_mib, 1) if budget_mib is not None else None,
                "reason": "tight_vram_smallest_fallback",
            }

    # Last resort: any non-embedding installed model.
    fallback = next((m for m in installed if "embed" not in m.lower()), None)
    return {
        "mode": canonical_mode,
        "model": fallback,
        "installed": fallback is not None,
        "reason": "any_installed_non_embed" if fallback else "no_ollama_model_installed",
    }


def collect_local_stack_status(
    *,
    base_url: str = OLLAMA_BASE_URL,
    port_probe: Callable[[int], bool] | None = None,
    ollama_probe: Callable[[], dict[str, Any]] | None = None,
    gpu_probe: Callable[[], dict[str, Any]] | None = None,
    mem_probe: Callable[[], dict[str, Any]] | None = None,
    working_form_dir: Path = DEFAULT_WORKING_FORM_DIR,
) -> dict[str, Any]:
    """Assemble live health, honest SoBinLex provenance, and VRAM-aware model recommendations."""
    now_ms = time.time() * 1000.0
    check_port = port_probe or probe_tcp_port
    mem = (mem_probe or probe_memory)()
    gpu = (gpu_probe or probe_gpu)()
    ollama = (ollama_probe or (lambda: probe_ollama(base_url=base_url)))()
    wf = load_working_form_status(working_form_dir)

    layers: list[dict[str, Any]] = []
    for svc_id, label, port, expected_on in KNOWN_SERVICES:
        up = check_port(port)
        if svc_id == "ollama":
            stats: dict[str, Any] = {
                "source": f"127.0.0.1:{port}",
                "count": len(ollama.get("models") or ()),
                "lastUpdate": now_ms if ollama.get("ok") else None,
                "status": "nominal" if ollama.get("ok") else "unavailable",
                "error": ollama.get("error") if not ollama.get("ok") else None,
            }
            enabled = True
        else:
            enabled = expected_on or up
            stats = {
                "source": f"127.0.0.1:{port}",
                "count": 1 if up else 0,
                "lastUpdate": now_ms if up else None,
                "status": "nominal" if up else ("unavailable" if expected_on else "off"),
                "error": None if up else (f"port :{port} not listening" if expected_on else "stopped to save VRAM"),
            }
        layers.append({"id": svc_id, "name": label, "enabled": enabled, "stats": stats})

    # Flash-1214 working form (local adapter OK, full 763B core GGUFs honestly off).
    layers.append({
        "id": "flash1214_working_form",
        "name": "Flash-1214 Working Form",
        "enabled": bool(wf.get("present") and wf.get("adapter_sha256_verified")),
        "stats": {
            "source": "docs/flash1214/working_form",
            "coverage": (
                f"{wf.get('upstream_present_count', 0)}/{wf.get('upstream_present_count', 0) + wf.get('upstream_missing_count', 0)} upstream blobs present"
                if wf.get("adapter_sha256_verified")
                else None
            ),
            "count": int(wf.get("upstream_present_count", 0)),
            "status": "partial" if wf.get("adapter_sha256_verified") else "unavailable",
            "partial": bool(wf.get("adapter_sha256_verified")),
            "error": None if wf.get("adapter_sha256_verified") else (wf.get("error") or "working form unverified"),
        },
    })

    # Compute effective free VRAM: account for already-loaded Ollama models if needed.
    vram_free = gpu.get("vram_free_mib") if gpu.get("ok") else None
    installed_names = [m["name"] for m in (ollama.get("models") or ())]
    loaded_names = [m["name"] for m in (ollama.get("loaded") or ())]
    recommended = {
        mode: select_model_for_mode(
            mode,
            installed_models=installed_names,
            loaded_models=loaded_names,
            vram_free_mib=vram_free,
        )
        for mode in ("basin-execution", "basin-modelling", "basin-observation", "isolated-eval")
    }

    snaps = [layer_snapshot(row, now_ms=now_ms) for row in layers]
    provenance = feed_provenance_envelope(snaps, now_ms=now_ms)
    tag = provenance_tag(provenance)
    headline = provenance_line(
        f"Ollama {len(installed_names)} models, RAM {mem.get('ram_available_gib', '?')} GiB free, "
        f"VRAM {vram_free if vram_free is not None else '?'} MiB free",
        tag,
    )

    sm = SelfModel(ObservationOperatorP(dim_in=16, dim_subspace=4))
    coord = ContextModeCoordinator()
    store = EntityContextStore()
    addr = Address.corner(0)
    store.select_tracked({"id": "local-runtime", "layerId": "ollama", "loaded": loaded_names})
    world_packet = build_fboy_world_packet(
        layers=layers,
        address=addr,
        self_model=sm,
        coordinator=coord,
        context_store=store,
        now_ms=now_ms,
    )
    catalog = compose_fboy_catalog({
        "world_packet_fn": lambda: world_packet,
        "layers_fn": lambda: layers,
        "address_fn": lambda: addr,
        "coordinator": coord,
        "self_model": sm,
    })

    return {
        "schema": "kgirl.fboy.local_runtime_status/v1",
        "headline": headline,
        "memory": mem,
        "gpu": gpu,
        "ollama": ollama,
        "working_form": wf,
        "recommended_models": recommended,
        "feed_provenance": provenance,
        "world_packet": world_packet,
        "available_tools": [t.name for t in catalog.list()],
    }


def _build_grounded_system_prompt(mode: str, selection: Mapping[str, Any], status: Mapping[str, Any]) -> str:
    note = status["feed_provenance"]["note"]
    model = selection.get("model")
    return (
        f"You are running inside kgirl's unified local FboY + SoBinLex runtime.\n"
        f"Active context mode: {mode} | Model: {model}\n"
        f"Honest provenance note: {note}\n"
        f"Only state facts consistent with the provenance above. Do not claim stopped services "
        f"(such as :8082 Qwen4 or missing Flash-1214 763B core weights) are live."
    )


def run_local_chat(
    prompt: str,
    *,
    mode: str = "execution",
    override_model: str | None = None,
    keep_alive: str = "2m",
    base_url: str = OLLAMA_BASE_URL,
    timeout_s: float = 120.0,
    status_fn: Callable[[], dict[str, Any]] | None = None,
    post_json: Callable[[str, Mapping[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one grounded local Ollama request through FboY + SoBinLex governance."""
    canonical_mode = normalize_mode(mode)
    coord = ContextModeCoordinator()
    status = (status_fn or (lambda: collect_local_stack_status(base_url=base_url)))()
    installed = [m["name"] for m in (status["ollama"].get("models") or ())]
    loaded = [m["name"] for m in (status["ollama"].get("loaded") or ())]
    vram_free = status["gpu"].get("vram_free_mib") if status["gpu"].get("ok") else None
    selection = select_model_for_mode(
        canonical_mode,
        installed_models=installed,
        loaded_models=loaded,
        vram_free_mib=vram_free,
        override_model=override_model,
    )
    model_name = selection.get("model")
    if not model_name:
        return {
            "ok": False,
            "mode": canonical_mode,
            "selection": selection,
            "error": "no usable Ollama model installed/available",
            "feed_provenance": status["feed_provenance"],
        }

    addr = MODE_TO_ADDRESS[canonical_mode]
    enabled_ids = [r["id"] for r in status["world_packet"]["layers"] if r.get("enabled") and r.get("id")]
    coord.enter_mode(canonical_mode, enabled_ids, origin="user", prior_address=Address.corner(0))
    system_prompt = _build_grounded_system_prompt(canonical_mode, selection, status)

    sender = post_json or (lambda url, body: _http_post_json(url, body, timeout_s=timeout_s))
    payload = {
        "model": model_name,
        "stream": False,
        "keep_alive": keep_alive,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
    }
    t0 = time.perf_counter()
    try:
        raw = sender(f"{base_url.rstrip('/')}/api/chat", payload)
    except (OSError, ValueError, urllib.error.URLError) as exc:
        restored = coord.exit_and_restore()
        return {
            "ok": False,
            "mode": canonical_mode,
            "address": addr.as_dict(),
            "selection": selection,
            "error": str(exc),
            "restored": restored,
            "feed_provenance": status["feed_provenance"],
        }
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    reply = ((raw.get("message") or {}).get("content") or "").strip()
    eval_count = int(raw.get("eval_count") or 0)
    eval_dur_s = float(raw.get("eval_duration") or 0) / 1e9
    tok_per_s = round(eval_count / eval_dur_s, 2) if eval_dur_s > 0 else None
    restored = coord.exit_and_restore()

    return {
        "ok": True,
        "mode": canonical_mode,
        "address": addr.as_dict(),
        "selection": selection,
        "reply": reply,
        "metrics": {
            "elapsed_ms": elapsed_ms,
            "prompt_eval_count": int(raw.get("prompt_eval_count") or 0),
            "eval_count": eval_count,
            "eval_tok_per_s": tok_per_s,
            "keep_alive": keep_alive,
        },
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "restored": restored,
        "feed_provenance": status["feed_provenance"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="kgirl-fboy-local")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="Inspect live GPU/RAM/Ollama/services with honest SoBinLex provenance")
    p_chat = sub.add_parser("chat", help="Send one grounded prompt through FboY + SoBinLex + local Ollama")
    p_chat.add_argument("prompt")
    p_chat.add_argument("--mode", default="execution", help="execution | modelling | observation | isolated-eval")
    p_chat.add_argument("--model", default="", help="Optional explicit Ollama model override")
    p_chat.add_argument("--keep-alive", default="2m", help="Ollama keep_alive (e.g. 2m, 5m, 0 to unload)")
    args = ap.parse_args(argv)

    if args.cmd == "status":
        print(json.dumps(collect_local_stack_status(), indent=2, sort_keys=True))
        return 0
    if args.cmd == "chat":
        res = run_local_chat(
            args.prompt,
            mode=args.mode,
            override_model=args.model or None,
            keep_alive=args.keep_alive,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("ok") else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
