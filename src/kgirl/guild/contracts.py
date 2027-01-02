from __future__ import annotations
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any

LANES = frozenset({"router", "next_op", "rerank", "review_prior", "idiom"})
STAGES = ("staged", "shadow", "advisory", "active", "retired")


def incumbent_fallback(reason: str) -> dict[str, Any]:
    return {"incumbent": "kgirl-agent-b0", "abstain": True, "reason": reason}


@dataclass(frozen=True)
class ExpertManifest:
    lane: str
    expert_id: str
    version: str
    lineage_definition: str
    rung: int
    timescale: str
    input_schema: str
    output_schema: str
    pinned_incumbent: str
    support: int = 0
    calibration: dict[str, float] = field(default_factory=dict)
    latency: dict[str, float] = field(
        default_factory=lambda: {"p95": 5.0, "p99": 10.0, "deadline": 20.0}
    )
    stage: str = "staged"
    scope: str = "session"
    seeds: tuple[float, ...] = ()
    manifest_hash: str = ""
    grade: str = ""
    reviewed: bool = False

    def __post_init__(self):
        if self.grade and self.grade not in {"A", "B", "C", "Negative"}:
            raise ValueError("invalid grade")
        if not isinstance(self.reviewed, bool):
            raise ValueError("reviewed must be boolean")
        if self.lane not in LANES:
            raise ValueError(f"unknown lane: {self.lane}")
        if self.rung < 0:
            raise ValueError("rung must be non-negative")
        if self.stage not in STAGES:
            raise ValueError(f"unknown stage: {self.stage}")
        if self.scope not in {"session", "repo", "global"}:
            raise ValueError("invalid scope")
        for key in ("p95", "p99", "deadline"):
            if float(self.latency.get(key, 0)) <= 0:
                raise ValueError("latency values must be positive")
        if self.manifest_hash and self.manifest_hash != self.digest():
            raise ValueError("manifest hash mismatch")

    def digest(self) -> str:
        data = asdict(self)
        data.pop("manifest_hash", None)
        data["seeds"] = list(self.seeds)
        return hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def signed_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["seeds"] = list(self.seeds)
        data["manifest_hash"] = self.digest()
        return data


def load_manifest(path: str | Path) -> ExpertManifest:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data["seeds"] = tuple(float(x) for x in data.get("seeds", ()))
    return ExpertManifest(**data)


def safe_artifact(path: str | Path) -> Any:
    path = Path(path)
    try:
        if path.suffix == ".json":
            return json.loads(path.read_text(encoding="utf-8"))
        if path.suffix in {".npy", ".npz"}:
            import numpy as np
            return np.load(path, allow_pickle=False)
        if path.suffix in {".pt", ".pth"}:
            import torch
            return torch.load(path, map_location="cpu", weights_only=True)
        raise ValueError(f"unsupported artifact type: {path.suffix}")
    except Exception:
        return incumbent_fallback("artifact_corrupt")
