"""Self-hosted local TA-ULS inference backend (`Backend` protocol) with HoloMemory + packed MatrixLinear support.

Loads promoted artifacts from an active lifecycle directory:
    <active_dir>/inference.pt    (packed MatrixLinear or dense TAULS checkpoint; fallback: model.pt)
    <active_dir>/tokenizer.json  (byte-level BPE tokenizer)
    <active_dir>/memory.npz      (optional HoloMemory)
    <active_dir>/memory.json     (optional fitted free-energy gate settings)

Hot-reloads automatically whenever artifact mtimes change, and acquires `llm.gpu.gpu_slot()` on CUDA so it
cooperates with Ollama and other GPU callers on the shared 8 GB card.
"""

from __future__ import annotations

import json
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Iterator

from .base import BackendError, Completion, Message
from .gpu import gpu_slot

_TAULS_QUANT_ALIASES: dict[str, str] = {
    "dense": "dense",
    "fp32": "dense",
    "float32": "dense",
    "full": "dense",
    "int8": "int8_outlier",
    "int8_outlier": "int8_outlier",
    "q8": "int8_outlier",
    "int4": "int4_outlier",
    "int4_outlier": "int4_outlier",
    "q4": "int4_outlier",
    "svd": "low_rank_svd",
    "low_rank": "low_rank_svd",
    "low_rank_svd": "low_rank_svd",
    "packed": "packed",
    "quant": "packed",
    "auto": "auto",
}


def _normalize_tauls_quant(quant: str | None) -> str | None:
    if not quant:
        return None
    key = quant.strip().lower().replace("-", "_")
    return _TAULS_QUANT_ALIASES.get(key, key)


class TAULSBackend:
    """`kgirl.harness.llm.base.Backend` backed by kgirl's evolved TA-ULS + HoloMemory model."""

    name = "tauls"

    def __init__(self, active_dir: str | Path, *, model_name: str = "tauls-local", device: str = "auto",
                 prefer_inference: bool = True, use_memory: bool = True, max_ctx_chars: int = 12000,
                 seed: float = 0.4123, checkpoint_path: str | Path | None = None,
                 tokenizer_path: str | Path | None = None, quant: str | None = None):
        raw = Path(active_dir)
        if checkpoint_path is None and raw.suffix == ".pt":
            checkpoint_path = raw
            active_dir = raw.parent
        self.active_dir = Path(active_dir)
        self.checkpoint_override = Path(checkpoint_path) if checkpoint_path is not None else None
        self.tokenizer_override = Path(tokenizer_path) if tokenizer_path is not None else None
        self.quant = _normalize_tauls_quant(quant)
        if self.quant == "dense":
            prefer_inference = False
        elif self.quant in ("int8_outlier", "int4_outlier", "low_rank_svd", "packed", "auto"):
            prefer_inference = True
        self.model = model_name
        self.device_spec = device
        self.prefer_inference = prefer_inference
        self.use_memory = use_memory
        self.max_ctx_chars = max_ctx_chars
        self.seed = seed
        self._lock = threading.Lock()
        self._call_seq = 0
        self._loaded_stamp: tuple | None = None
        self._model = None
        self._tok = None
        self._mem = None
        self._gate: dict | None = None
        self._device = None
        self._packed_layers = 0
        self._active_quant = self.quant or ("packed" if prefer_inference else "dense")

    def _base(self) -> Path:
        """The generation folder `active` points at, resolved once per load. session_evolve promotes a generation by
        swapping the `active` symlink, so reading every artifact from one resolved folder never mixes generations."""
        return self.active_dir.resolve()

    def _checkpoint_path(self, base: Path | None = None) -> Path | None:
        if self.checkpoint_override is not None:
            p = self.checkpoint_override.expanduser().resolve()
            return p if p.exists() else None
        base = base or self._base()
        inf = base / "inference.pt"
        mod = base / "model.pt"
        best = base / "best.pt"
        latest = base / "latest.pt"
        if self.prefer_inference and inf.exists():
            return inf
        for cand in (mod, best, latest, inf):
            if cand.exists():
                return cand
        return None

    def _tokenizer_path(self, base: Path | None = None) -> Path | None:
        if self.tokenizer_override is not None:
            p = self.tokenizer_override.expanduser().resolve()
            return p if p.exists() else None
        base = base or self._base()
        candidates = [
            base / "tokenizer.json",
            base.parent / "tokenizer.json",
            base.parent / "data" / "tokenizer.json",
            base.parent.parent / "lifecycle" / "active" / "tokenizer.json",
            base.parent.parent / "model" / "tokenizer.json",
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        return None

    def available(self) -> bool:
        try:
            import torch  # noqa: F401
        except (ImportError, OSError):
            return False
        base = self._base()
        return self._tokenizer_path(base) is not None and self._checkpoint_path(base) is not None

    def _stamp(self, base: Path, ckpt: Path, tok_p: Path) -> tuple:
        mem_p = base / "memory.npz"
        gate_p = base / "memory.json"
        return (
            str(base),
            str(ckpt),
            ckpt.stat().st_mtime_ns,
            tok_p.stat().st_mtime_ns,
            mem_p.stat().st_mtime_ns if mem_p.exists() else 0,
            gate_p.stat().st_mtime_ns if gate_p.exists() else 0,
            self.quant or "",
        )

    def _ensure_loaded(self) -> None:
        base = self._base()
        ckpt = self._checkpoint_path(base)
        tok_p = self._tokenizer_path(base)
        if ckpt is None or tok_p is None:
            raise BackendError(f"tauls active artifacts not found in {self.active_dir}")
        stamp = self._stamp(base, ckpt, tok_p)
        with self._lock:
            if self._loaded_stamp == stamp and self._model is not None and self._tok is not None:
                return
            from ...tauls.holo import HoloMemory
            from ...tauls.tokenizer import Tokenizer
            from ...tauls.train import resolve_device
            from ...tauls.weight_bank import (
                MatrixLinear,
                QuantPolicy,
                dequantize_model,
                load_packed,
                quantize_model,
            )

            dev = resolve_device(self.device_spec)
            tok = Tokenizer.load(tok_p)
            model, meta = load_packed(ckpt, dev)
            model.eval()
            loaded_modes = {
                getattr(m, "mode", "") for m in model.modules() if isinstance(m, MatrixLinear)
            } - {""}
            if self.quant == "dense" and loaded_modes:
                model = dequantize_model(model).to(dev)
                model.eval()
                loaded_modes = set()
            elif self.quant in ("int8_outlier", "int4_outlier", "low_rank_svd"):
                if loaded_modes != {self.quant}:
                    model, _ = quantize_model(model, QuantPolicy(prefer_mode=self.quant))
                    model = model.to(dev)
                    model.eval()
                    loaded_modes = {self.quant}
            elif self.quant == "auto" and not loaded_modes:
                model, _ = quantize_model(model, QuantPolicy(prefer_mode="auto"))
                model = model.to(dev)
                model.eval()
                loaded_modes = {
                    getattr(m, "mode", "") for m in model.modules() if isinstance(m, MatrixLinear)
                } - {""}

            mem = None
            gate_cfg = None
            mem_p = base / "memory.npz"
            gate_p = base / "memory.json"
            if self.use_memory and mem_p.exists() and gate_p.exists():
                try:
                    loaded_mem = HoloMemory.load(mem_p)
                    if loaded_mem.dim == model.cfg.d_model and loaded_mem.vocab == model.cfg.vocab_size:
                        raw_gate = json.loads(gate_p.read_text(encoding="utf-8"))
                        gate_cfg = raw_gate.get("gate") or raw_gate.get("score", {}).get("gate")
                        if isinstance(gate_cfg, dict):
                            mem = loaded_mem
                except (OSError, ValueError, KeyError):
                    mem = None
                    gate_cfg = None

            self._device = dev
            self._tok = tok
            self._model = model
            self._mem = mem
            self._gate = gate_cfg
            self._packed_layers = sum(1 for m in model.modules() if isinstance(m, MatrixLinear))
            self._active_quant = (
                ",".join(sorted(loaded_modes))
                if loaded_modes
                else str((meta or {}).get("quant_mode") or "dense")
            )
            self._loaded_stamp = stamp

    def _format_prompt(self, system: str, messages: list[Message]) -> str:
        parts: list[str] = []
        if system.strip():
            parts.append(f"<|system|>{system.strip()}")
        for m in messages:
            tag = "<|assistant|>" if m.role == "assistant" else "<|system|>" if m.role == "system" else "<|user|>"
            parts.append(f"{tag}{m.content}")
        parts.append("<|assistant|>")
        joined = "\n".join(parts)
        if len(joined) > self.max_ctx_chars:
            joined = joined[-self.max_ctx_chars:]
        return joined

    def complete(self, system: str, messages: list[Message], max_tokens: int = 256,
                 temperature: float = 0.7, stop: list[str] | None = None, **kwargs) -> Completion:
        del kwargs
        self._ensure_loaded()
        from ...tauls import chaos
        from ...tauls.improve import generate_with_memory

        prompt = self._format_prompt(system, messages)
        raw_ids = self._tok.encode(prompt) or [self._tok.eot]
        ctx = self._model.cfg.ctx
        req = max(1, int(max_tokens))
        reserve = min(req, max(1, ctx // 4))
        ids = raw_ids[-max(1, ctx - reserve):] or [self._tok.eot]
        budget = max(1, min(req, max(1, ctx - len(ids))))
        with self._lock:
            self._call_seq += 1
            call_id = self._call_seq
        sampler = chaos.Sampler(self.seed, chaos.stream_id("tauls_backend", call_id))
        stop_ids = {self._tok.eot}
        for sp in ("<|user|>", "<|system|>"):
            if sp in self._tok.specials:
                stop_ids.add(self._tok.specials[sp])

        ctx_mgr = gpu_slot() if self._device.type == "cuda" else nullcontext()
        with ctx_mgr:
            if self._mem is not None and self._gate is not None:
                out_ids = generate_with_memory(
                    self._model, self._mem, self._gate, ids, budget,
                    temperature=temperature, stop=stop_ids, sampler=sampler,
                )
                used_memory = True
            else:
                out_ids = self._model.generate(
                    ids, budget, temperature=temperature, stop=stop_ids, sampler=sampler,
                )
                used_memory = False

        clean_ids = [t for t in out_ids if t not in stop_ids]
        text = self._tok.decode(clean_ids)
        stop_reason = "eos" if (out_ids and out_ids[-1] in stop_ids) else "length"
        if stop:
            earliest: int | None = None
            for s in stop:
                if not s:
                    continue
                idx = text.find(s)
                if idx != -1 and (earliest is None or idx < earliest):
                    earliest = idx
            if earliest is not None:
                text = text[:earliest]
                stop_reason = "stop"

        return Completion(
            text=text,
            model=self.model,
            backend=self.name,
            input_tokens=len(ids),
            output_tokens=len(clean_ids),
            stop_reason=stop_reason,
            meta={"used_memory": used_memory, "packed_layers": self._packed_layers, "quant": self._active_quant},
        )

    def stream(self, system: str, messages: list[Message], max_tokens: int = 256,
               temperature: float = 0.7, stop: list[str] | None = None,
               usage: dict | None = None, **kwargs) -> Iterator[str]:
        comp = self.complete(system, messages, max_tokens=max_tokens,
                             temperature=temperature, stop=stop, **kwargs)
        text = comp.text
        step = 32
        for i in range(0, len(text), step):
            yield text[i:i + step]
        if usage is not None:
            usage["input_tokens"] = comp.input_tokens
            usage["output_tokens"] = comp.output_tokens
            usage["done_reason"] = comp.stop_reason
