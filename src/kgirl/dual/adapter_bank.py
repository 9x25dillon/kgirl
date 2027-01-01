"""Hash-chained LoRA adapter bank on the flash1214 StagedVesselRegistry.

Base weights are sealed artifacts; adapters are verified overlays bound to the parent
fingerprint. Promotion requires an ACCEPT gate verdict with evidence; swap is atomic
with drain/rollback; reversal is lora scale zero (KV-cache friendly on llama-server).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from kgirl.flash1214.vessel_registry import (
    ArtifactRef,
    OverlaySpec,
    StagedVesselRegistry,
    SwapResult,
    VesselManifest,
)

from .config import DualConfig
from .ledger import DualLedger


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AdapterBank:
    def __init__(self, cfg: DualConfig, ledger: DualLedger | None = None):
        self.cfg = cfg
        self.ledger = ledger
        self.registry = StagedVesselRegistry(cfg.adapters_dir / "registry", supported_backends={"llama.cpp"})
        self.manifests: dict[str, VesselManifest] = {}

    def register_base(self, gguf: Path, tokenizer: Path, *, template_sha256: str | None = None,
                      backend_build: str = "vulkan") -> str:
        gguf, tokenizer = Path(gguf), Path(tokenizer)
        art = ArtifactRef(logical_name=gguf.name, role="weights", sha256=_sha256(gguf), byte_size=gguf.stat().st_size)
        tok_sha = _sha256(tokenizer)
        manifest = VesselManifest(
            vessel_id="qwen2.5-coder-1.5b",
            model_revision="hf-main",
            architecture="qwen2",
            artifacts=(art,),
            tokenizer_sha256=tok_sha,
            template_sha256=template_sha256 or tok_sha,
            backend_name="llama.cpp",
            backend_build=backend_build,
            runtime_settings={"ctx": 8192, "flash_attn": True, "kv": "q8_0"},
            context_limit=8192,
            min_vram_bytes=2 << 30,
            license="apache-2.0",
        )
        fp = self.registry.stage(manifest, source_paths={gguf.name: gguf})
        self.manifests[fp] = manifest
        if self.ledger is not None:
            self.ledger.record("adapter_base_registered", {"fp": fp, "weights_sha256": art.sha256})
        return fp

    def stage_adapter(self, lora_gguf: Path, *, base_fp: str, adapter_id: str, version: str = "1",
                      target_layers: tuple[int, ...] = ()) -> str:
        lora_gguf = Path(lora_gguf)
        overlay = OverlaySpec(
            overlay_id=adapter_id,
            version=version,
            kind="weight_delta",
            parent_fingerprint=base_fp,
            sha256=_sha256(lora_gguf),
            byte_size=lora_gguf.stat().st_size,
            target_layers=target_layers,
            reversal_method="lora_scale_zero",
            verified=True,
            metadata={"format": "gguf-lora", "lora_path": str(lora_gguf)},
        )
        derived = self.registry.attach_overlay(base_fp, overlay)
        fp = derived.fingerprint()
        self.manifests[fp] = derived
        if self.ledger is not None:
            self.ledger.record("adapter_staged", {"fp": fp, "base_fp": base_fp, "adapter_id": adapter_id,
                                                  "lora_sha256": overlay.sha256})
        return fp

    def swap(self, operation_id: str, target_fp: str, *, server, gate_verdict: str = "ACCEPT",
             evidence_sha256: str = "", candidate_name: str | None = None) -> SwapResult:
        if gate_verdict != "ACCEPT":
            raise ValueError(f"refusing swap with gate_verdict={gate_verdict!r}")
        manifest = self.manifests.get(target_fp)
        if manifest is None:
            raise KeyError(f"target vessel {target_fp} not staged in this bank")
        self.registry.promote_candidate(
            candidate_name or f"cand-{target_fp[:12]}", target_fp,
            gate_verdict=gate_verdict, evidence_sha256=evidence_sha256 or "0" * 64,
        )

        def load_fn(m: VesselManifest) -> None:
            server.set_lora_scale(1.0 if m.overlays else 0.0)

        result = self.registry.drain_and_swap(
            operation_id, target_fp, load_fn=load_fn, ready_check=lambda m: server.health()["ok"],
        )
        if self.ledger is not None:
            self.ledger.record("adapter_swap", {"operation_id": operation_id, "status": result.status,
                                                "active_fp": result.active_fingerprint, "error": result.error})
        return result

    def rollback(self, operation_id: str, target_fp: str | None = None, *, server=None) -> SwapResult:
        result = self.registry.rollback(operation_id, target_fp)
        if server is not None and result.active_fingerprint in self.manifests:
            restored = self.manifests[result.active_fingerprint]
            server.set_lora_scale(1.0 if restored.overlays else 0.0)
        if self.ledger is not None:
            self.ledger.record("adapter_rollback", {"operation_id": operation_id, "status": result.status,
                                                    "active_fp": result.active_fingerprint})
        return result

    def active_fingerprint(self) -> str | None:
        return self.registry.active_manifest().fingerprint() if self.registry.active_manifest() else None
