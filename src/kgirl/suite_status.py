"""Stdlib-only local status & entry surface for the kgirl production integration build.

Zero side effects: never loads model weights, never modifies state, never promotes checkpoints.
Reports:
  - Present `kgirl` packages/subsystems
  - Installed vs missing optional Python dependencies
  - Vendored experimental modules and their honest gate status (`HOLD` where applicable)
  - Optional read-only HTTP health probes for local endpoints (`--check-live`)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

CORE_SUBSYSTEMS: tuple[str, ...] = (
    "harness",
    "harness.atlas",
    "harness.soup",
    "harness.console",
    "harness.mind",
    "harness.helix",
    "harness.holo",
    "harness.jev",
    "harness.llm",
    "harness.agent_service",
    "harness.mcp_server",
    "harness.nexus",
    "tauls",
    "temper",
    "efl",
    "ecse",
    "eos_moe",
    "evolve",
    "guild",
    "iwme",
    "life",
    "neutronics",
    "nihiline",
    "resonance",
    "vessel",
    "data_analyzer",
)

OPTIONAL_DEPS: dict[str, tuple[str, ...]] = {
    "ml": ("torch", "numpy", "scipy", "safetensors", "transformers"),
    "web": ("fastapi", "uvicorn", "pydantic", "httpx", "requests"),
    "cli": ("rich", "psutil"),
    "data": ("pandas", "sklearn", "sympy", "networkx", "matplotlib"),
    "embeddings": ("sentence_transformers", "faiss"),
    "qlora": ("peft", "bitsandbytes", "accelerate", "trl"),
    "dev": ("pytest",),
}

DEFAULT_ENDPOINTS: dict[str, str] = {
    "ollama": "http://127.0.0.1:11434/api/tags",
    "qwen4_ref_8081": "http://127.0.0.1:8081/health",
    "qwen4_cand_8082": "http://127.0.0.1:8082/health",
    "mesh_v1_8090": "http://127.0.0.1:8090/health",
    "council_v2_exp_8091": "http://127.0.0.1:8091/health",
}


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _probe_url(url: str, timeout: float = 1.5) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            raw = resp.read(2048).decode("utf-8", errors="replace")
            info: dict[str, Any] = {"up": True, "http": resp.status}
            if raw.strip().startswith("{"):
                try:
                    data = json.loads(raw)
                    for k in ("status", "experimental", "ready_for_production", "active", "session_num"):
                        if k in data:
                            info[k] = data[k]
                except json.JSONDecodeError:
                    pass
            return info
    except Exception as exc:
        return {"up": False, "error": type(exc).__name__}


def collect_status(check_live: bool = False) -> dict[str, Any]:
    pkg_root = Path(__file__).resolve().parent
    subsystems: dict[str, bool] = {}
    for sub in CORE_SUBSYSTEMS:
        rel = sub.replace(".", "/")
        subsystems[sub] = (pkg_root / rel).is_dir() or (pkg_root / f"{rel}.py").is_file()

    deps: dict[str, dict[str, bool]] = {}
    missing_summary: list[str] = []
    for group, mods in OPTIONAL_DEPS.items():
        gmap = {}
        for m in mods:
            ok = _module_available(m)
            gmap[m] = ok
            if not ok:
                missing_summary.append(f"{group}:{m}")
        deps[group] = gmap

    # Detect repo root when running from source checkout
    repo_root = pkg_root.parents[1] if len(pkg_root.parents) >= 2 else pkg_root
    exp_modules = {
        "resonant_council_auditor": {
            "present": (repo_root / "research" / "resonant_council" / "audit.py").is_file(),
            "status": "tool_ready_read_only",
        },
        "qwen4_council_v2": {
            "present": (repo_root / "research" / "qwen4_council_experimental" / "council_v2" / "server.py").is_file(),
            "status": "EXPERIMENTAL_HOLD",
            "note": "Does not modify Qwen :8082 weights or KV cache; v6 audit.py = 19 PASS / 4 FAIL / 2 HOLD.",
        },
    }

    payload: dict[str, Any] = {
        "package": "kgirl",
        "version": "2026.12.24",
        "python": sys.version.split()[0],
        "package_root": str(pkg_root),
        "subsystems_present": sum(1 for v in subsystems.values() if v),
        "subsystems_total": len(subsystems),
        "subsystems": subsystems,
        "optional_dependencies": deps,
        "missing_optional": missing_summary,
        "experimental": exp_modules,
        "entrypoints": {
            "cli": "kgirl (kgirl.harness.cli:main)",
            "status": "kgirl-suite-status (kgirl.suite_status:main)",
            "console": "kgirl console (kgirl.harness.console.server:serve)",
            "mcp": "kgirl mcp (kgirl.harness.mcp_server)",
        },
    }
    if check_live:
        payload["live_endpoints"] = {k: _probe_url(u) for k, u in DEFAULT_ENDPOINTS.items()}
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect local kgirl build modules, optional deps, and endpoint status.")
    ap.add_argument("--json", action="store_true", help="Emit JSON output.")
    ap.add_argument("--check-live", action="store_true", help="Probe local HTTP endpoints read-only.")
    args = ap.parse_args(argv)
    st = collect_status(check_live=args.check_live)
    if args.json:
        print(json.dumps(st, indent=2))
        return 0
    print(f"kgirl {st['version']} (Python {st['python']})")
    print(f"  Subsystems: {st['subsystems_present']}/{st['subsystems_total']} present")
    print(f"  Missing optional deps ({len(st['missing_optional'])}): {', '.join(st['missing_optional']) or 'none'}")
    for name, info in st["experimental"].items():
        print(f"  Experimental [{name}]: present={info['present']} status={info['status']}")
    if "live_endpoints" in st:
        for k, v in st["live_endpoints"].items():
            state = f"UP ({v.get('http')})" if v["up"] else f"DOWN ({v.get('error')})"
            extra = " [EXPERIMENTAL]" if v.get("experimental") else ""
            print(f"  Endpoint {k}: {state}{extra}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
