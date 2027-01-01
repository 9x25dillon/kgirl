"""Public-safe canonical registry of kgirl subsystems, surfaces, services, and archive slots.

Local filesystem paths, reviewed source inventories, and machine-specific backup drive mounts are
loaded dynamically from environment variables or ``COLLECTION/MANIFEST.json`` so this package stays
clean and portable across machines (and safe for public Arch Linux packaging).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def flot_home() -> Path:
    return Path(
        os.environ.get("FLOTENSUATION_HOME") or (Path.home() / "fLOTENSUATION")
    ).expanduser()


def kgirl_home() -> Path:
    return Path(os.environ.get("KGIRL_HOME") or (Path.home() / ".kgirl")).expanduser()


def live_portal_path() -> Path:
    state = Path(os.environ.get("XDG_STATE_HOME") or "~/.local/state").expanduser()
    if not state.is_absolute():
        state = Path.home() / ".local/state"
    return state / "kgirl-unified" / "presentation" / "index.html"


def collection_dir() -> Path:
    env = os.environ.get("KGIRL_COLLECTION_DIR")
    if env:
        return Path(env).expanduser()
    return flot_home() / "COLLECTION-2027-01-01"


@dataclass(frozen=True)
class Component:
    id: str
    name: str
    category: str
    role: str
    classification: str  # PUBLIC | INTERNAL | LOCAL-ONLY | CONFIDENTIAL
    entrypoint: str = ""
    port: int | None = None
    rel_path: str = ""
    notes: str = ""


COMPONENTS: tuple[Component, ...] = (
    # Unified interfaces & entrypoints
    Component(
        "unified",
        "kgirl Unified Portal & CLI",
        "interface",
        "Single launcher, read-only status dashboard, and offline HTML presentation portal",
        "PUBLIC",
        "kgirl-unified status",
        None,
        "src/kgirl/unified",
    ),
    Component(
        "studio",
        "Nexus Studio (Web Console)",
        "interface",
        "Single local web UI for chat, Desk, approvals, tools, Council, and artifacts",
        "PUBLIC",
        "kgirl-studio --open",
        8770,
        "src/kgirl/studio",
    ),
    Component(
        "flotensuation",
        "FLoTENSUATION Console (TUI)",
        "interface",
        "Retro-RGB Textual console with Mind A/B panes, wallpaper cycling, and captures",
        "PUBLIC",
        "kgirl-flotensuation",
        None,
        "src/kgirl/flotensuation",
    ),
    Component(
        "tui",
        "kgirl Terminal UI",
        "interface",
        "Full terminal chat and workspace interface",
        "PUBLIC",
        "kgirl ui",
        None,
        "src/kgirl/harness/ui",
    ),
    Component(
        "cli",
        "kgirl Harness CLI & MCP",
        "interface",
        "Daemon, Atlas index, Soup memory, Jev swarm, Helix, Mind, Doctor, and MCP server",
        "PUBLIC",
        "kgirl --help",
        None,
        "src/kgirl/harness",
    ),
    Component(
        "second",
        "Desktop Cursor Companion",
        "interface",
        "Optional local-only desktop companion (offline speech + QML overlay)",
        "LOCAL-ONLY",
        "kgirl-unified second",
        None,
        "",
        "Local-only; never bundled in public packages",
    ),
    # Services & local backends
    Component(
        "daemon",
        "kgirl Shared Daemon",
        "service",
        "Unix-socket service (~/.kgirl/agent.sock) coordinating agents, jobs, and undo journal",
        "INTERNAL",
        "kgirl daemon status",
        None,
        "src/kgirl/harness/agent_service",
    ),
    Component(
        "ollama",
        "Ollama Local Backend",
        "service",
        "Local LLM inference runtime (shared local GPU)",
        "PUBLIC",
        "ollama ps",
        11434,
        "",
    ),
    Component(
        "council",
        "Council v2 Router",
        "service",
        "Optional CPU/hybrid multi-model mesh router",
        "INTERNAL",
        "systemctl --user status kgirl-council",
        8091,
        "",
    ),
    Component(
        "judge",
        "Local Judge Server",
        "service",
        "Optional on-demand judge llama-server backend",
        "INTERNAL",
        "systemctl --user status kgirl-qwen4",
        8082,
        "",
    ),
    Component(
        "lanchat",
        "LAN / Router Chat",
        "service",
        "Optional loopback LAN chat service",
        "INTERNAL",
        "systemctl --user status kgirl-lanchat",
        8790,
        "",
    ),
    Component(
        "watch",
        "kgirl-watch Monitor",
        "service",
        "Read-only failure watcher with desktop notifications",
        "INTERNAL",
        "kgirl-watch log",
        None,
        "",
    ),
    Component(
        "vault",
        "kgirl-vault Backup",
        "service",
        "Versioned multi-drive backup tool",
        "INTERNAL",
        "kgirl-vault status",
        None,
        "",
    ),
    # Core Python engines & safety layers
    Component(
        "dual",
        "Dual-Mind Orchestrator",
        "engine",
        "Mind A evolving TA-ULS learner + Mind B supervised TEMPER/judge autopilot",
        "PUBLIC",
        "kgirl-dual status",
        None,
        "src/kgirl/dual",
    ),
    Component(
        "tauls",
        "TA-ULS v2 Engine",
        "engine",
        "Causal TA-ULS model, trainer, distillation, capacity morphing, quantization, weight bank, LGD-LR",
        "PUBLIC",
        "python3 -m kgirl.tauls --help",
        None,
        "src/kgirl/tauls",
    ),
    Component(
        "temper",
        "TEMPER Evidence Gates",
        "safety",
        "Stage-2 paired suite, leak screen, and G0-G4 promotion gates",
        "PUBLIC",
        "python3 -m kgirl.temper --help",
        None,
        "src/kgirl/temper",
    ),
    Component(
        "vessel",
        "Vessel Identity & Ledger",
        "safety",
        "MatrixDB hash-chained ledger, CKA geometry, and invariance checks",
        "PUBLIC",
        "python3 -m kgirl.vessel --help",
        None,
        "src/kgirl/vessel",
    ),
    Component(
        "ecse",
        "ECSE Invariant Harness",
        "safety",
        "GenesisDial presets, CommitGate, invariants, and fault injection",
        "PUBLIC",
        "",
        None,
        "src/kgirl/ecse",
    ),
    Component(
        "eos_moe",
        "EOS-MoE Prime Store",
        "safety",
        "Sealed prime-CRT weight store and retrieval router",
        "PUBLIC",
        "",
        None,
        "src/kgirl/eos_moe",
    ),
    Component(
        "efl",
        "EFL v2 Verification",
        "safety",
        "Energy/fractal coherence verification and trajectory registry",
        "PUBLIC",
        "kgirl efl --help",
        None,
        "src/kgirl/efl",
    ),
    Component(
        "voice",
        "Voice Policy & Helper",
        "safety",
        "Boot-OFF single-socket voice helper delegating all routing and floors to desktop_policy",
        "PUBLIC",
        "",
        None,
        "src/kgirl/harness/voice",
    ),
    Component(
        "desktop_policy",
        "Desktop Policy & Floors",
        "safety",
        "Shared hard safety floors and Tier A/B/C delay-launch policy before full_exec",
        "PUBLIC",
        "",
        None,
        "src/kgirl/harness/mind/desktop_policy.py",
    ),
    Component(
        "fboy",
        "FboY / Governance Contracts",
        "engine",
        "Mixture-addressed basin architecture and governance contracts",
        "PUBLIC",
        "python3 -m kgirl.fboy --help",
        None,
        "src/kgirl/fboy",
    ),
    Component(
        "flash1214",
        "Flash-1214 Registry",
        "engine",
        "Vessel registry hotswap discipline (external weights excluded — HOLD)",
        "PUBLIC",
        "",
        None,
        "src/kgirl/flash1214",
    ),
    Component(
        "camp",
        "Camp Emergence",
        "research",
        "Loop and renewal emergence drills and evaluations",
        "PUBLIC",
        "",
        None,
        "src/kgirl/camp",
    ),
    Component(
        "truth",
        "Truth Ledger",
        "safety",
        "Sealed verification records and honesty tracking",
        "PUBLIC",
        "",
        None,
        "src/kgirl/truth",
    ),
    Component(
        "chirality",
        "Chirality (ICG v2)",
        "research",
        "ICG v2 reference package",
        "PUBLIC",
        "",
        None,
        "src/kgirl/chirality",
    ),
    Component(
        "evolve",
        "ChaosRNG & Evolution",
        "engine",
        "Deterministic logistic-map ChaosRNG and MAP-Elites",
        "PUBLIC",
        "",
        None,
        "src/kgirl/evolve",
    ),
    Component(
        "guild",
        "Guild Certification",
        "safety",
        "Competency and certification research lane",
        "PUBLIC",
        "",
        None,
        "src/kgirl/guild",
    ),
    Component(
        "helix",
        "Helix State Harness",
        "engine",
        "Versioned state, token ledger, and quote-checked defect review harness",
        "PUBLIC",
        "python3 -m kgirl.harness.helix --help",
        None,
        "src/kgirl/harness/helix",
    ),
    Component(
        "data_analyzer",
        "Data Analyzer",
        "module",
        "Statistical, correlation, and streaming analysis package",
        "PUBLIC",
        "python3 -m kgirl.data_analyzer --help",
        None,
        "src/kgirl/data_analyzer",
    ),
    # Optional local-only companions & sibling repos (never bundled into public packages)
    Component(
        "pocket",
        "kgirl-pocket",
        "companion",
        "Optional phone companion daemon and mobile bridge",
        "LOCAL-ONLY",
        "kgirl-pocket status",
        None,
        "",
        "Local-only; external companion",
    ),
    Component(
        "medu",
        "Local Sentry Guard",
        "safety",
        "Optional local-only AST guard and signed-weight sentry repo",
        "LOCAL-ONLY",
        "",
        None,
        "",
        "Local-only sibling worktree; excluded from public packages",
    ),
    Component(
        "web",
        "Router Chat Frontend",
        "companion",
        "Optional static LAN chat frontend",
        "INTERNAL",
        "",
        None,
        "",
        "External companion repo",
    ),
    Component(
        "helix_kernel",
        "Standalone Helix Kernel",
        "companion",
        "Standalone Helix kernel experiment and tests",
        "INTERNAL",
        "",
        None,
        "",
        "External companion repo",
    ),
    Component(
        "codex_hooks",
        "Agent Safety Hooks",
        "safety",
        "Lifecycle, provenance, protected-file, and risk-gate hook scripts",
        "INTERNAL",
        "",
        None,
        "",
        "Configured locally via sibling branch",
    ),
    Component(
        "newthought",
        "NewThought Service",
        "research",
        "Optional standalone associative thought service",
        "INTERNAL",
        "",
        None,
        "",
        "Separate sibling worktree",
    ),
    Component(
        "legacy_archive",
        "Historical Archives",
        "archive",
        "Previous releases, legacy scripts, and confidential local archives",
        "CONFIDENTIAL",
        "",
        None,
        "",
        "Kept strictly local; never published",
    ),
)


@dataclass(frozen=True)
class BackupTarget:
    id: str
    label: str
    path: Path
    device_hint: str = ""


def default_backup_targets() -> tuple[BackupTarget, ...]:
    """Return configured backup slots using env overrides (never embeds machine-specific UUIDs)."""
    col = collection_dir()
    targets: list[BackupTarget] = [
        BackupTarget(
            "ssd1",
            "Primary SSD (Collection)",
            Path(os.environ["KGIRL_BACKUP_SSD1"]).expanduser()
            if os.environ.get("KGIRL_BACKUP_SSD1")
            else col,
            os.environ.get("KGIRL_BACKUP_SSD1_DEV", "primary"),
        )
    ]
    if os.environ.get("KGIRL_BACKUP_SSD2"):
        targets.append(
            BackupTarget(
                "ssd2",
                "Secondary SSD",
                Path(os.environ["KGIRL_BACKUP_SSD2"]).expanduser(),
                os.environ.get("KGIRL_BACKUP_SSD2_DEV", "secondary"),
            )
        )
    if os.environ.get("KGIRL_BACKUP_HDD"):
        targets.append(
            BackupTarget(
                "hdd",
                "Archive HDD",
                Path(os.environ["KGIRL_BACKUP_HDD"]).expanduser(),
                os.environ.get("KGIRL_BACKUP_HDD_DEV", "hdd"),
            )
        )
    return tuple(targets)


def load_backup_targets(
    manifest: dict[str, Any] | None = None,
) -> tuple[BackupTarget, ...]:
    """Prefer env-configured targets; fall back to local ``MANIFEST.json`` backup_targets if present."""
    if os.environ.get("KGIRL_BACKUP_SSD2") or os.environ.get("KGIRL_BACKUP_HDD"):
        return default_backup_targets()
    raw = (manifest or {}).get("backup_targets") or []
    if raw:
        loaded = []
        for entry in raw:
            tid = str(entry.get("id") or "").strip()
            path = str(entry.get("path") or "").strip()
            if tid and path:
                loaded.append(
                    BackupTarget(
                        tid,
                        str(entry.get("label") or tid),
                        Path(path).expanduser(),
                        str(entry.get("device_hint") or ""),
                    )
                )
        if loaded:
            return tuple(loaded)
    return default_backup_targets()


def registry_dict(manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    targets = load_backup_targets(manifest)
    return {
        "components": [c.__dict__ for c in COMPONENTS],
        "reviewed_sources": list((manifest or {}).get("reviewed_sources") or []),
        "backup_targets": [
            {
                "id": t.id,
                "label": t.label,
                "path": str(t.path),
                "device_hint": t.device_hint,
            }
            for t in targets
        ],
        "field_defaults": {
            "flot_home": str(flot_home()),
            "kgirl_home": str(kgirl_home()),
            "collection_dir": str(collection_dir()),
        },
    }

