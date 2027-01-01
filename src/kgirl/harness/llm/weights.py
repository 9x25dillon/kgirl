"""Multi-model, multi-weight, and multi-quant discovery & routing registry.

Discovers available weights across:
  1. Local Ollama models and their GGUF quantization tags (`/api/tags`: Q4_K_M, Q5_K_M, Q8_0, IQ4_XS, fp16, ...).
  2. Local TA-ULS weight stacks and checkpoints (`runs/tauls/lifecycle/active`, `generations/*`, `study2x2/*`,
     custom `.pt` paths) with selectable matrix quantization (`dense`, `int8_outlier`, `int4_outlier`,
     `low_rank_svd`, `auto`).
  3. Cloud Anthropic models (when configured).

Maps situations (`fast`, `code`, `reason`, `deep`, `chat`, `light`, `tauls`, `tauls-quant`, `tauls-dense`,
`tauls-int4`, `tauls-svd`, `cloud`, plus user-defined situations in `<KGIRL_HOME>/weight_routes.json`) to
concrete `Backend` instances without restarting kgirl.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .anthropic_backend import DEFAULT_SCOUT_MODEL, AnthropicBackend
from .base import Backend
from .profiles import QWEN35, model_profile, ollama_backend
from .tauls_backend import TAULSBackend, _normalize_tauls_quant

TAULS_QUANTS = ("dense", "int8_outlier", "int4_outlier", "low_rank_svd", "auto")

SITUATION_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "description": "Low-latency triage, quick edits, and fast per-step decisions",
        "candidates": [
            {"backend": "ollama", "model": "qwen2.5-coder:1.5b"},
            {"backend": "ollama", "model": "qwen2.5:3b"},
            {"backend": "ollama", "model": "llama3.2:3b"},
            {"backend": "tauls", "weights": "active", "quant": "int8_outlier"},
            {"backend": "ollama", "model": "qwen2.5-coder:7b"},
        ],
    },
    "light": {
        "description": "Minimal VRAM footprint (~1-2 GB) when the GPU is busy",
        "candidates": [
            {"backend": "tauls", "weights": "active", "quant": "int8_outlier"},
            {"backend": "ollama", "model": "qwen2.5-coder:1.5b"},
            {"backend": "ollama", "model": "qwen2.5:3b"},
            {"backend": "ollama", "model": "llama3.2:3b"},
        ],
    },
    "code": {
        "description": "Primary code editing, debugging, and module building",
        "candidates": [
            {"backend": "ollama", "model": "qwen2.5-coder:7b"},
            {"backend": "ollama", "model": "qwen2.5-coder:14b"},
            {"backend": "ollama", "model": "qwen2.5-coder:1.5b"},
        ],
    },
    "reason": {
        "description": "Deep analysis, architecture review, and multi-step reasoning",
        "candidates": [
            {"backend": "ollama", "model": "deepseek-r1-distill-7b"},
            {"backend": "ollama", "model": QWEN35},
            {"backend": "ollama", "model": "qwen2.5-coder:14b"},
            {"backend": "ollama", "model": "qwen2.5-coder:7b"},
        ],
    },
    "deep": {
        "description": "Highest-capacity available model for hard design and review",
        "candidates": [
            {"backend": "ollama", "model": "qwen2.5-coder:14b"},
            {"backend": "ollama", "model": QWEN35},
            {"backend": "ollama", "model": "deepseek-r1-distill-7b"},
            {"backend": "ollama", "model": "qwen2.5-coder:7b"},
        ],
    },
    "chat": {
        "description": "Balanced interactive conversation and workstation operator",
        "candidates": [
            {"backend": "ollama", "model": "qwen2.5-coder:7b"},
            {"backend": "ollama", "model": "llama3.2:3b"},
            {"backend": "ollama", "model": "qwen2.5:3b"},
        ],
    },
    "tauls": {
        "description": "Self-hosted local TA-ULS promoted lifecycle stack (packed int8_outlier + HoloMemory)",
        "candidates": [
            {"backend": "tauls", "weights": "active", "quant": "int8_outlier"},
        ],
    },
    "tauls-quant": {
        "description": "Local TA-ULS quantized packed weights (int8_outlier)",
        "candidates": [
            {"backend": "tauls", "weights": "active", "quant": "int8_outlier"},
        ],
    },
    "tauls-int8": {
        "description": "Local TA-ULS per-row int8 + fp16 outlier weights",
        "candidates": [
            {"backend": "tauls", "weights": "active", "quant": "int8_outlier"},
        ],
    },
    "tauls-int4": {
        "description": "Local TA-ULS 4-bit group-quantized + fp16 outlier weights",
        "candidates": [
            {"backend": "tauls", "weights": "active", "quant": "int4_outlier"},
        ],
    },
    "tauls-svd": {
        "description": "Local TA-ULS low-rank SVD factorized weights",
        "candidates": [
            {"backend": "tauls", "weights": "active", "quant": "low_rank_svd"},
        ],
    },
    "tauls-dense": {
        "description": "Local TA-ULS full-precision dense weights (model.pt)",
        "candidates": [
            {"backend": "tauls", "weights": "active", "quant": "dense"},
        ],
    },
    "cloud": {
        "description": "Cloud Anthropic model (requires ANTHROPIC_API_KEY and local-only off)",
        "candidates": [
            {"backend": "anthropic", "model": DEFAULT_SCOUT_MODEL},
        ],
    },
}


@dataclass(frozen=True)
class WeightEntry:
    id: str
    backend: str
    model: str
    quant: str
    size_bytes: int = 0
    vram_gb: float = 0.0
    path: str = ""
    params: str = ""
    situations: tuple[str, ...] = field(default_factory=tuple)
    available: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_line(self) -> str:
        size_mb = f"{self.size_bytes / (1024 * 1024):.1f} MB" if self.size_bytes else "-"
        extra = f" ({self.params})" if self.params else ""
        loc = f"  [{self.path}]" if self.path else ""
        return f"{self.id:<40} {self.backend:<9} quant={self.quant:<14} {size_mb:<10}{extra}{loc}"


def _default_tauls_roots() -> list[Path]:
    roots: list[Path] = []
    code_env = os.environ.get("KGIRL_CODE", "").strip()
    if code_env:
        roots.append(Path(code_env).expanduser() / "runs" / "tauls")
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "runs" / "tauls"
        if cand.is_dir():
            roots.append(cand)
            break
    home_env = os.environ.get("KGIRL_HOME", "").strip()
    home_dir = Path(home_env).expanduser() if home_env else (Path.home() / ".kgirl")
    roots.append(home_dir / "tauls")
    seen: set[Path] = set()
    out: list[Path] = []
    for r in roots:
        try:
            res = r.resolve()
        except OSError:
            continue
        if res not in seen and res.is_dir():
            seen.add(res)
            out.append(res)
    return out


def _routes_file(home: Path | None = None) -> Path:
    if home is not None:
        return Path(home) / "weight_routes.json"
    raw = os.environ.get("KGIRL_HOME", "").strip()
    base = Path(raw).expanduser() if raw else (Path.home() / ".kgirl")
    return base / "weight_routes.json"


def _infer_situations_for_ollama(name: str, quant: str) -> tuple[str, ...]:
    low = name.lower()
    tags: list[str] = []
    if "1.5b" in low or ":1b" in low or ":3b" in low:
        tags.extend(["fast", "light"])
    if "coder" in low:
        tags.append("code")
    if "r1" in low or "reason" in low or "think" in low or "qwen3" in low:
        tags.extend(["reason", "deep"])
    if "14b" in low or "32b" in low:
        tags.append("deep")
    if not tags or "7b" in low or "3b" in low:
        tags.append("chat")
    if quant:
        tags.append(quant.lower())
    return tuple(dict.fromkeys(tags))


def discover_ollama_weights(host: str | None = None, timeout: float = 2.0) -> list[WeightEntry]:
    base = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
    if not base.startswith("http"):
        base = "http://" + base
    req = urllib.request.Request(base + "/api/tags", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - local Ollama API
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return []
    out: list[WeightEntry] = []
    for item in data.get("models") or []:
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        details = item.get("details") or {}
        quant = str(details.get("quantization_level") or "default").strip()
        params = str(details.get("parameter_size") or "").strip()
        size_b = int(item.get("size") or 0)
        prof = model_profile(name)
        vram = prof.vram_gb or round(size_b / (1024 ** 3), 2)
        out.append(WeightEntry(
            id=f"ollama:{name}",
            backend="ollama",
            model=name,
            quant=quant,
            size_bytes=size_b,
            vram_gb=vram,
            params=params,
            situations=_infer_situations_for_ollama(name, quant),
            available=True,
        ))
    return out


def _manifest_quant(folder: Path) -> str:
    mf = folder / "manifest.json"
    if not mf.is_file():
        return "packed"
    try:
        data = json.loads(mf.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "packed"
    quant = data.get("quantization") or data.get("quant") or {}
    if isinstance(quant, dict):
        mode = quant.get("selected_mode") or quant.get("mode") or quant.get("prefer_mode")
        if mode:
            return str(mode)
    return "packed"


def discover_tauls_weights(roots: list[Path] | None = None) -> list[WeightEntry]:
    scan_roots = roots if roots is not None else _default_tauls_roots()
    entries: list[WeightEntry] = []
    seen_paths: set[str] = set()

    def _add_dir(label: str, folder: Path) -> None:
        if not folder.is_dir():
            return
        resolved = folder.resolve()
        inf = resolved / "inference.pt"
        mod = resolved / "model.pt"
        best = resolved / "best.pt"
        if inf.is_file() and str(inf) not in seen_paths:
            seen_paths.add(str(inf))
            q = _manifest_quant(resolved)
            entries.append(WeightEntry(
                id=f"tauls:{label}:{q}",
                backend="tauls",
                model=f"tauls-{label}",
                quant=q,
                size_bytes=inf.stat().st_size,
                vram_gb=round(inf.stat().st_size / (1024 ** 3), 3),
                path=str(inf),
                situations=("tauls", "tauls-quant", "light", q),
                available=True,
            ))
        dense_file = mod if mod.is_file() else (best if best.is_file() else None)
        if dense_file is not None and str(dense_file) not in seen_paths:
            seen_paths.add(str(dense_file))
            entries.append(WeightEntry(
                id=f"tauls:{label}:dense",
                backend="tauls",
                model=f"tauls-{label}",
                quant="dense",
                size_bytes=dense_file.stat().st_size,
                vram_gb=round(dense_file.stat().st_size / (1024 ** 3), 3),
                path=str(dense_file),
                situations=("tauls", "tauls-dense", "dense"),
                available=True,
            ))

    for root in scan_roots:
        if not root.is_dir():
            continue
        _add_dir("active", root / "lifecycle" / "active")
        gens = root / "lifecycle" / "generations"
        if gens.is_dir():
            for child in sorted(gens.iterdir()):
                if child.is_dir():
                    _add_dir(child.name, child)
        _add_dir("stage2-active", root / "stage2" / "state" / "active")
        study = root / "study2x2"
        if study.is_dir():
            for child in sorted(study.iterdir()):
                if child.is_dir() and (child / "best.pt").is_file():
                    _add_dir(child.name, child)
    return entries


class WeightRegistry:
    """Catalog and factory for switching models, weight checkpoints, and quantizations per situation."""

    def __init__(self, *, home: Path | None = None, ollama_host: str | None = None,
                 tauls_roots: list[Path] | None = None):
        self.home = Path(home) if home is not None else None
        self.ollama_host = ollama_host
        self.tauls_roots = tauls_roots
        self._custom_situations: dict[str, dict[str, Any]] = {}
        self._load_custom()

    def _load_custom(self) -> None:
        path = _routes_file(self.home)
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(data, dict):
            sits = data.get("situations") if isinstance(data.get("situations"), dict) else data
            for k, v in sits.items():
                if isinstance(k, str) and isinstance(v, dict):
                    self._custom_situations[k.strip().lower()] = dict(v)

    def save_situation(self, name: str, *, model: str | None = None, weights: str | None = None,
                       quant: str | None = None, backend: str | None = None,
                       description: str = "") -> dict[str, Any]:
        key = (name or "").strip().lower()
        if not key:
            raise ValueError("situation name is required")
        spec: dict[str, Any] = {}
        if backend:
            spec["backend"] = backend
        if model:
            spec["model"] = model
        if weights:
            spec["weights"] = weights
        if quant:
            spec["quant"] = quant
        if not spec:
            raise ValueError("save_situation needs at least one of model, weights, or quant")
        entry = {"description": description or f"Custom route for {key}", "candidates": [spec]}
        self._custom_situations[key] = entry
        path = _routes_file(self.home)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"situations": self._custom_situations}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return entry

    def situations(self) -> dict[str, dict[str, Any]]:
        merged = {k: dict(v) for k, v in SITUATION_PRESETS.items()}
        merged.update(self._custom_situations)
        return merged

    def catalog(self) -> list[WeightEntry]:
        items: list[WeightEntry] = []
        items.extend(discover_ollama_weights(self.ollama_host))
        items.extend(discover_tauls_weights(self.tauls_roots))
        if os.environ.get("KGIRL_LOCAL_ONLY") != "1":
            cloud = AnthropicBackend()
            items.append(WeightEntry(
                id=f"anthropic:{cloud.model}",
                backend="anthropic",
                model=cloud.model,
                quant="cloud",
                situations=("cloud", "reason", "deep"),
                available=cloud.available(),
            ))
        return items

    def resolve_tauls_path(self, weights: str | None = None) -> Path | None:
        raw = (weights or "").strip()
        if raw and raw not in ("active", "default", "tauls"):
            cand = Path(raw).expanduser()
            if cand.exists():
                return cand.resolve()
            for entry in discover_tauls_weights(self.tauls_roots):
                if raw.lower() in (entry.id.lower(), entry.model.lower(), Path(entry.path).parent.name.lower()):
                    return Path(entry.path)
        for root in (self.tauls_roots if self.tauls_roots is not None else _default_tauls_roots()):
            active = root / "lifecycle" / "active"
            if active.exists():
                return active.resolve()
        found = discover_tauls_weights(self.tauls_roots)
        return Path(found[0].path) if found else None

    def match_ollama_quant(self, model: str, quant: str | None) -> str:
        """Pick an installed Ollama tag matching `model` + `quant` when present, else compose cleanly."""
        if not quant:
            return model
        q_low = quant.strip().lower().replace("-", "_")
        installed = discover_ollama_weights(self.ollama_host)
        base = model.split(":", 1)[0].lower()
        for item in installed:
            if item.model.lower() == model.lower() and item.quant.lower().replace("-", "_") == q_low:
                return item.model
        for item in installed:
            if item.model.split(":", 1)[0].lower() == base:
                if q_low in item.model.lower().replace("-", "_") or item.quant.lower().replace("-", "_") == q_low:
                    return item.model
        if ":" in model:
            return f"{model}-{quant}" if quant.lower() not in model.lower() else model
        return f"{model}:{quant}"

    def build_backend(self, *, model: str | None = None, weights: str | None = None,
                      quant: str | None = None, backend: str | None = None,
                      device: str = "auto", timeout: float = 300.0) -> tuple[Backend, dict[str, str]]:
        """Build a concrete Backend from any combination of model name, weight path/id, and quant."""
        spec_backend = (backend or "").strip().lower()
        spec_model = (model or "").strip()
        spec_weights = (weights or "").strip()
        spec_quant = (quant or "").strip() or None

        if spec_model.startswith("ollama:"):
            spec_backend = "ollama"
            spec_model = spec_model.split(":", 1)[1]
        elif spec_model.startswith("tauls:"):
            spec_backend = "tauls"
            parts = spec_model.split(":")
            spec_weights = parts[1] if len(parts) > 1 else "active"
            if len(parts) > 2 and not spec_quant:
                spec_quant = parts[2]
            spec_model = f"tauls-{spec_weights}"
        elif spec_model.startswith("anthropic:") or spec_model.startswith("claude"):
            spec_backend = "anthropic"
            spec_model = spec_model.split(":", 1)[1] if ":" in spec_model else spec_model
        elif spec_weights or spec_model.lower() == "tauls" or spec_model.endswith(".pt"):
            spec_backend = "tauls"
            if spec_model.endswith(".pt") and not spec_weights:
                spec_weights = spec_model
                spec_model = f"tauls-{Path(spec_weights).parent.name}"

        if spec_backend == "tauls":
            resolved = self.resolve_tauls_path(spec_weights or "active")
            if resolved is None:
                raise ValueError(f"no TA-ULS weights found for {spec_weights or 'active'!r}")
            norm_q = _normalize_tauls_quant(spec_quant)
            label = spec_model or f"tauls-{resolved.parent.name if resolved.is_file() else resolved.name}"
            if norm_q and norm_q not in label:
                label = f"{label}:{norm_q}"
            b = TAULSBackend(
                resolved,
                model_name=label,
                device=device,
                quant=norm_q,
            )
            return b, {
                "backend": "tauls",
                "model": b.model,
                "quant": norm_q or b._active_quant,
                "weights": str(resolved),
            }

        if spec_backend == "anthropic":
            b = AnthropicBackend(spec_model or DEFAULT_SCOUT_MODEL)
            return b, {"backend": "anthropic", "model": b.model, "quant": "cloud", "weights": "cloud"}

        if not spec_model:
            if spec_quant:
                installed = discover_ollama_weights(self.ollama_host)
                q_low = spec_quant.lower().replace("-", "_")
                for item in installed:
                    if q_low in item.quant.lower().replace("-", "_") or q_low in item.model.lower().replace("-", "_"):
                        spec_model = item.model
                        break
            if not spec_model:
                raise ValueError("specify a model name, weight path, or situation")

        chosen_model = self.match_ollama_quant(spec_model, spec_quant)
        b = ollama_backend(chosen_model, host=self.ollama_host, timeout=timeout)
        return b, {
            "backend": "ollama",
            "model": b.model,
            "quant": spec_quant or "ollama-default",
            "weights": b.model,
        }

    def resolve_situation(self, situation: str, *, quant: str | None = None,
                          weights: str | None = None, device: str = "auto") -> tuple[Backend, dict[str, str]]:
        key = (situation or "").strip().lower()
        table = self.situations()
        if key not in table:
            known = ", ".join(sorted(table))
            raise ValueError(f"unknown situation {situation!r}; available: {known}")
        candidates = table[key].get("candidates") or []
        installed_ollama = {w.model.lower() for w in discover_ollama_weights(self.ollama_host)}
        first_built: tuple[Backend, dict[str, str]] | None = None
        last_err: Exception | None = None
        for cand in candidates:
            try:
                b, info = self.build_backend(
                    model=cand.get("model"),
                    weights=weights or cand.get("weights"),
                    quant=quant or cand.get("quant"),
                    backend=cand.get("backend"),
                    device=device,
                )
            except ValueError as exc:
                last_err = exc
                continue
            info["situation"] = key
            if first_built is None:
                first_built = (b, info)
            if info["backend"] == "ollama" and installed_ollama:
                m_low = info["model"].lower()
                if m_low in installed_ollama or f"{m_low}:latest" in installed_ollama:
                    return b, info
                continue
            if b.available():
                return b, info
        if first_built is not None:
            return first_built
        raise ValueError(f"no backend could be built for situation {situation!r}: {last_err}")

    def render_catalog(self, active_roles: dict[str, list[str]] | None = None) -> str:
        lines: list[str] = []
        if active_roles:
            lines.append("ACTIVE ROLES:")
            for role, chain in active_roles.items():
                lines.append(f"  {role:<8} -> {', '.join(chain) or '(empty)'}")
            lines.append("")
        items = self.catalog()
        lines.append("AVAILABLE MODELS / WEIGHTS / QUANTS:")
        if items:
            for item in items:
                lines.append("  " + item.format_line())
        else:
            lines.append("  (no live Ollama models or local TA-ULS weights discovered)")
        lines.append("")
        lines.append("SITUATIONS:")
        for name, cfg in sorted(self.situations().items()):
            desc = cfg.get("description", "")
            first = (cfg.get("candidates") or [{}])[0]
            target = first.get("model") or first.get("weights") or ""
            q = first.get("quant")
            q_txt = f" [quant={q}]" if q else ""
            lines.append(f"  {name:<14} -> {target}{q_txt}  — {desc}")
        lines.append("")
        lines.append("TA-ULS RUNTIME QUANTS: " + ", ".join(TAULS_QUANTS))
        return "\n".join(lines)
