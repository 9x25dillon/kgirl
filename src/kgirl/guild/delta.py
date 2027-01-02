"""Discardable, rank-capped session deltas.

The permanent WeightBank is never opened here. Session artifacts are written to a
caller-owned directory and loaded with weights_only=True.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any
try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = object

FORMAT = "kgirl-guild-delta-v1"

def state_digest(module: Any) -> str:
    if torch is None: raise RuntimeError("torch is required for DeltaLinear")
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode()); h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class DeltaLinear(nn.Module):
    def __init__(self, base: "nn.Linear", rank: int = 4):
        if torch is None: raise RuntimeError("torch is required for DeltaLinear")
        if not isinstance(base, nn.Linear): raise TypeError("base must be nn.Linear")
        if rank < 1 or rank > min(base.in_features, base.out_features): raise ValueError("invalid rank")
        super().__init__()
        self.base = base
        for p in self.base.parameters(): p.requires_grad_(False)
        self.delta_a = nn.Linear(base.in_features, rank, bias=False)
        self.delta_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.delta_a.weight)
        nn.init.zeros_(self.delta_b.weight)
        self.rank = rank
        self.base_sha256 = state_digest(base)

    def forward(self, x):
        return self.base(x) + self.delta_b(self.delta_a(x))

    def payload(self) -> dict[str, Any]:
        return {"format": FORMAT, "rank": self.rank, "base_sha256": self.base_sha256,
                "delta_a": self.delta_a.state_dict(), "delta_b": self.delta_b.state_dict()}

    def save(self, path: str | Path) -> None:
        if torch is None: raise RuntimeError("torch is required")
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.payload(), path)

    @classmethod
    def load(cls, base: "nn.Linear", path: str | Path) -> "DeltaLinear":
        if torch is None: raise RuntimeError("torch is required")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format") != FORMAT: raise ValueError("unsupported delta format")
        obj = cls(base, int(payload["rank"]))
        if payload.get("base_sha256") != obj.base_sha256: raise ValueError("base hash mismatch")
        obj.delta_a.load_state_dict(payload["delta_a"]); obj.delta_b.load_state_dict(payload["delta_b"])
        return obj
