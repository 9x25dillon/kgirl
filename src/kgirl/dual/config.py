from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from kgirl.paths import QWEN4_ROOT


@dataclass
class DualConfig:
    home: Path = Path.home() / ".kgirl" / "dual"
    judge_port: int = 8092
    coder_port: int = 8093
    api_port: int = 8795
    council_port: int = 8091
    ollama_base_url: str = "http://127.0.0.1:11434"
    llama_server: Path = QWEN4_ROOT / "llama.cpp/build/bin/llama-server"
    judge_model_dir: Path = QWEN4_ROOT / "models/qwen4-gguf/UD-Q4_K_XL"
    mesh_source: Path = QWEN4_ROOT / "runs/tauls_qwen4_mesh"
    dial_preset: int = 1
    local_only: bool = True
    vram_margin_mib: float = 600.0
    judge_gpu_min_free_mib: float = 7600.0
    thermal_alert_c: float = 95.0

    @property
    def mind_a_dir(self) -> Path:
        return self.home / "mind_a"

    @property
    def adapters_dir(self) -> Path:
        return self.home / "adapters"

    @property
    def ledger_path(self) -> Path:
        return self.home / "ledger.db"

    @property
    def config_path(self) -> Path:
        return self.home / "config.json"

    @property
    def coder_base_dir(self) -> Path:
        return self.home / "models" / "Qwen2.5-Coder-1.5B"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            out[f.name] = str(value) if isinstance(value, Path) else value
        return out

    def save(self, path: Path | None = None) -> Path:
        target = Path(path) if path is not None else self.config_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | None = None) -> DualConfig:
        cfg = cls()
        env_home = os.environ.get("KGIRL_DUAL_HOME")
        if env_home:
            cfg.home = Path(env_home)
        target = Path(path) if path is not None else cfg.config_path
        if target.exists():
            data = json.loads(target.read_text(encoding="utf-8"))
            known = {f.name for f in fields(cls)}
            unknown = set(data) - known
            if unknown:
                raise ValueError(f"unknown config keys: {sorted(unknown)}")
            for f in fields(cls):
                if f.name not in data:
                    continue
                value = data[f.name]
                setattr(cfg, f.name, Path(value) if f.type in (Path, "Path") else value)
        if os.environ.get("KGIRL_LOCAL_ONLY") == "0":
            cfg.local_only = False
        return cfg
