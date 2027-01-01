"""Distribution-aware matrix bank, quantization, low-rank factorization, and MatrixDB provenance for TA-ULS.

Every 2-D linear weight matrix is profiled by its spectral and statistical distribution (`WeightProfile`) to
select how it is stored and called at inference time:

    dense          standard float weight (small matrices or forced dense)
    low_rank_svd   W ≈ A @ B (rank r capturing >= energy_target of Σ sᵢ²); reduces both memory and FLOPs
    int8_outlier   per-row symmetric int8 bulk + sparse fp16 outliers (|w| > sigma · row_std)
    int4_outlier   group-wise symmetric signed 4-bit bulk (packed 2 nibbles/uint8) + sparse fp16 outliers

`WeightBank` stores dense and packed matrices in `kgirl.vessel.matrixdb.MatrixDB` with content-addressed
deduplication and a hash-chained provenance ledger.
"""

from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..vessel.matrixdb import MatrixDB
from .julia_bridge import analyze_local
from .model import TAULS, TAULSConfig

MODES = ("dense", "low_rank_svd", "int8_outlier", "int4_outlier")


@dataclass(frozen=True)
class WeightProfile:
    shape: tuple[int, int]
    condition: float
    stable_rank: float
    spectral_entropy: float
    kfp_fluctuation: float
    weight_entropy: float
    overall_stability: float
    stability_class: str
    rms: float
    kurtosis: float
    outlier_ratio: float
    rank_energy: int
    effective_rank_ratio: float
    low_rank_savings: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class QuantPolicy:
    min_elems: int = 2048
    low_rank_energy: float = 0.99
    low_rank_max_ratio: float = 0.55
    int4_min_stability: float = 0.55
    int4_max_kurtosis: float = 6.0
    group_size: int = 32
    outlier_sigma: float = 3.5
    max_outlier_frac: float = 0.02
    allow_int4: bool = True
    prefer_mode: str = "auto"          # auto | int8_outlier | int4_outlier | low_rank_svd | dense
    quantize_head: bool = False

    def validate(self) -> "QuantPolicy":
        if self.prefer_mode not in ("auto", *MODES):
            raise ValueError(f"prefer_mode must be 'auto' or one of {MODES}, got {self.prefer_mode!r}")
        if self.group_size < 2:
            raise ValueError("group_size must be >= 2")
        return self


def analyze_weight_distribution(w: np.ndarray, *, energy_target: float = 0.99) -> WeightProfile:
    """Spectral + statistical profile of a 2-D weight matrix."""
    arr = np.asarray(w, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D matrix, got shape {arr.shape}")
    m, n = arr.shape
    base = analyze_local(arr)
    s = np.linalg.svd(arr, compute_uv=False)
    s2 = s * s
    total = float(s2.sum())
    if total <= 0.0 or len(s) == 0:
        rank_energy = 1
    else:
        cum = np.cumsum(s2) / total
        rank_energy = int(np.searchsorted(cum, energy_target) + 1)
        rank_energy = max(1, min(rank_energy, len(s)))

    rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
    var = float(arr.var()) if arr.size else 0.0
    if var > 1e-24:
        centered = arr - arr.mean()
        kurtosis = float(np.mean(centered ** 4) / (var * var))
    else:
        kurtosis = 3.0
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    outlier_ratio = max_abs / max(rms, 1e-12)
    min_dim = max(1, min(m, n))
    eff_ratio = float(base["stable_rank"]) / min_dim
    savings = float(rank_energy * (m + n)) / max(1, m * n)

    return WeightProfile(
        shape=(m, n),
        condition=float(base["condition"]),
        stable_rank=float(base["stable_rank"]),
        spectral_entropy=float(base["spectral_entropy"]),
        kfp_fluctuation=float(base["kfp_fluctuation"]),
        weight_entropy=float(base["weight_entropy"]),
        overall_stability=float(base["overall_stability"]),
        stability_class=str(base["stability_class"]),
        rms=rms,
        kurtosis=kurtosis,
        outlier_ratio=outlier_ratio,
        rank_energy=rank_energy,
        effective_rank_ratio=eff_ratio,
        low_rank_savings=savings,
    )


def choose_call_mode(profile: WeightProfile, shape: tuple[int, int], policy: QuantPolicy) -> str:
    """Select the inference storage/call representation for a matrix given its profile and policy."""
    policy.validate()
    m, n = shape
    if m * n < policy.min_elems:
        return "dense"
    if policy.prefer_mode != "auto":
        if policy.prefer_mode == "int4_outlier" and not policy.allow_int4:
            return "int8_outlier"
        return policy.prefer_mode
    if profile.low_rank_savings <= policy.low_rank_max_ratio:
        return "low_rank_svd"
    if (policy.allow_int4 and profile.overall_stability >= policy.int4_min_stability
            and profile.kurtosis <= policy.int4_max_kurtosis):
        return "int4_outlier"
    return "int8_outlier"


# ---------------------------------------------------------------------- packing / unpacking


def _extract_outliers(w: np.ndarray, sigma: float, max_frac: float
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split w into (bulk, out_rows, out_cols, out_vals) keeping at most max_frac largest outliers."""
    w32 = np.asarray(w, dtype=np.float32)
    if max_frac <= 0.0 or w32.size == 0:
        empty_i = np.zeros(0, dtype=np.int32)
        return w32.copy(), empty_i, empty_i, np.zeros(0, dtype=np.float32)
    row_std = np.maximum(w32.std(axis=1, keepdims=True), 1e-8)
    mask = np.abs(w32) > (sigma * row_std)
    cap = int(w32.size * max_frac)
    if cap <= 0 or not mask.any():
        empty_i = np.zeros(0, dtype=np.int32)
        return w32.copy(), empty_i, empty_i, np.zeros(0, dtype=np.float32)
    rows, cols = np.nonzero(mask)
    if len(rows) > cap:
        mags = np.abs(w32[rows, cols])
        top = np.argpartition(-mags, cap - 1)[:cap]
        top.sort()
        rows, cols = rows[top], cols[top]
    vals = w32[rows, cols].astype(np.float32)
    bulk = w32.copy()
    bulk[rows, cols] = 0.0
    return bulk, rows.astype(np.int32), cols.astype(np.int32), vals


def pack_int8_outlier(w: np.ndarray, sigma: float = 3.5, max_frac: float = 0.02) -> dict[str, np.ndarray]:
    """Pack a 2-D matrix into per-row symmetric int8 plus sparse fp16 outliers."""
    bulk, rows, cols, vals = _extract_outliers(w, sigma, max_frac)
    amax = np.maximum(np.abs(bulk).max(axis=1), 1e-8)
    scale = (amax / 127.0).astype(np.float32)
    q = np.clip(np.rint(bulk / scale[:, None]), -127, 127).astype(np.int8)
    return {
        "q": q,
        "scale": scale,
        "out_rows": rows,
        "out_cols": cols,
        "out_vals": vals.astype(np.float16),
    }


def unpack_int8_outlier(packed: dict[str, np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """Reconstruct float32 matrix from int8 + sparse outlier dictionary."""
    q = np.asarray(packed["q"], dtype=np.float32)
    scale = np.asarray(packed["scale"], dtype=np.float32)
    w = (q * scale[:, None]).reshape(shape)
    rows = np.asarray(packed["out_rows"], dtype=np.int64)
    if rows.size:
        cols = np.asarray(packed["out_cols"], dtype=np.int64)
        vals = np.asarray(packed["out_vals"], dtype=np.float32)
        w[rows, cols] += vals
    return w


def pack_int4_outlier(w: np.ndarray, group_size: int = 32, sigma: float = 3.5,
                      max_frac: float = 0.02) -> dict[str, Any]:
    """Pack a 2-D matrix into group-wise symmetric signed 4-bit nibbles (2 per uint8) + sparse outliers."""
    out_features, in_features = w.shape
    gs = max(2, int(group_size))
    bulk, rows, cols, vals = _extract_outliers(w, sigma, max_frac)
    n_groups = max(1, math.ceil(in_features / gs))
    group_cols = n_groups * gs
    pad = group_cols - in_features
    if pad:
        bulk = np.pad(bulk, ((0, 0), (0, pad)), mode="constant")
    grouped = bulk.reshape(out_features, n_groups, gs)
    gmax = np.maximum(np.abs(grouped).max(axis=2, keepdims=True), 1e-8)
    scales = (gmax[..., 0] / 7.0).astype(np.float16)
    scales_f32 = np.maximum(scales.astype(np.float32), 1e-8)[..., None]
    q_signed = np.clip(np.rint(grouped / scales_f32), -7, 7).astype(np.int8).reshape(out_features, group_cols)
    if group_cols % 2:
        q_signed = np.pad(q_signed, ((0, 0), (0, 1)), mode="constant")
    q_u = (q_signed.astype(np.int16) + 8).astype(np.uint8)
    low = q_u[:, 0::2] & 0x0F
    high = (q_u[:, 1::2] & 0x0F) << 4
    q_packed = (low | high).astype(np.uint8)
    return {
        "q_packed": q_packed,
        "scales": scales,
        "group_size": gs,
        "in_features": in_features,
        "out_rows": rows,
        "out_cols": cols,
        "out_vals": vals.astype(np.float16),
    }


def unpack_int4_outlier(packed: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    """Reconstruct float32 matrix from packed int4 + sparse outlier dictionary."""
    out_features, in_features = shape
    gs = int(packed["group_size"])
    q_packed = np.asarray(packed["q_packed"], dtype=np.uint8)
    scales = np.asarray(packed["scales"], dtype=np.float32)
    n_groups = scales.shape[1]
    group_cols = n_groups * gs
    low = (q_packed & 0x0F).astype(np.int16) - 8
    high = ((q_packed >> 4) & 0x0F).astype(np.int16) - 8
    q_full = np.empty((out_features, q_packed.shape[1] * 2), dtype=np.float32)
    q_full[:, 0::2] = low
    q_full[:, 1::2] = high
    grouped = q_full[:, :group_cols].reshape(out_features, n_groups, gs)
    w = (grouped * scales[..., None]).reshape(out_features, group_cols)[:, :in_features].copy()
    rows = np.asarray(packed["out_rows"], dtype=np.int64)
    if rows.size:
        cols = np.asarray(packed["out_cols"], dtype=np.int64)
        vals = np.asarray(packed["out_vals"], dtype=np.float32)
        w[rows, cols] += vals
    return w


def factor_low_rank_svd(w: np.ndarray, energy_target: float = 0.99) -> tuple[np.ndarray, np.ndarray, int]:
    """Truncated SVD factors A (m, r) and B (r, n) such that W ≈ A @ B preserves energy_target of Σ sᵢ²."""
    arr = np.asarray(w, dtype=np.float64)
    u, s, vh = np.linalg.svd(arr, full_matrices=False)
    s2 = s * s
    total = float(s2.sum())
    if total <= 0.0 or len(s) == 0:
        r = 1
    else:
        r = int(np.searchsorted(np.cumsum(s2) / total, energy_target) + 1)
        r = max(1, min(r, len(s)))
    rt = np.sqrt(s[:r])
    a = (u[:, :r] * rt).astype(np.float32)
    b = (rt[:, None] * vh[:r, :]).astype(np.float32)
    return a, b, r


# ---------------------------------------------------------------------- inference linear module


class MatrixLinear(nn.Module):
    """Inference-time linear module storing weights in their distribution-selected representation."""

    def __init__(self, in_features: int, out_features: int, mode: str, *, has_bias: bool = False,
                 group_size: int = 32):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"unsupported MatrixLinear mode {mode!r}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.mode = mode
        self.group_size = int(group_size)
        if not has_bias:
            self.register_buffer("bias", None)

    def _set_bias(self, bias: torch.Tensor | None) -> None:
        if bias is None:
            self.register_buffer("bias", None)
        else:
            self.register_buffer("bias", bias.detach().clone())

    @classmethod
    def from_linear(cls, linear: nn.Linear, mode: str, policy: QuantPolicy = QuantPolicy()
                    ) -> tuple["MatrixLinear", dict[str, Any]]:
        """Convert a float `nn.Linear` into a `MatrixLinear` under `mode`, returning `(module, metrics)`."""
        policy.validate()
        w_t = linear.weight.detach()
        device = w_t.device
        dtype = w_t.dtype if w_t.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
        w_np = w_t.float().cpu().numpy()
        out_f, in_f = w_np.shape
        mod = cls(in_f, out_f, mode, has_bias=(linear.bias is not None), group_size=policy.group_size)
        mod._set_bias(linear.bias.detach().to(device=device, dtype=dtype) if linear.bias is not None else None)

        if mode == "dense":
            mod.register_buffer("weight", w_t.to(device=device, dtype=dtype))
            w_rec = w_np
        elif mode == "low_rank_svd":
            a, b, rank = factor_low_rank_svd(w_np, policy.low_rank_energy)
            mod.register_buffer("factor_a", torch.from_numpy(a).to(device=device, dtype=dtype))
            mod.register_buffer("factor_b", torch.from_numpy(b).to(device=device, dtype=dtype))
            w_rec = a @ b
            mod.rank = rank
        elif mode == "int8_outlier":
            p = pack_int8_outlier(w_np, policy.outlier_sigma, policy.max_outlier_frac)
            mod.register_buffer("q_int8", torch.from_numpy(p["q"]).to(device=device))
            mod.register_buffer("scale", torch.from_numpy(p["scale"]).to(device=device))
            mod.register_buffer("out_rows", torch.from_numpy(p["out_rows"]).to(device=device, dtype=torch.long))
            mod.register_buffer("out_cols", torch.from_numpy(p["out_cols"]).to(device=device, dtype=torch.long))
            mod.register_buffer("out_vals", torch.from_numpy(p["out_vals"]).to(device=device))
            w_rec = unpack_int8_outlier(p, w_np.shape)
        else:  # int4_outlier
            p = pack_int4_outlier(w_np, policy.group_size, policy.outlier_sigma, policy.max_outlier_frac)
            mod.register_buffer("q_packed", torch.from_numpy(p["q_packed"]).to(device=device))
            mod.register_buffer("scales", torch.from_numpy(p["scales"]).to(device=device))
            mod.register_buffer("out_rows", torch.from_numpy(p["out_rows"]).to(device=device, dtype=torch.long))
            mod.register_buffer("out_cols", torch.from_numpy(p["out_cols"]).to(device=device, dtype=torch.long))
            mod.register_buffer("out_vals", torch.from_numpy(p["out_vals"]).to(device=device))
            w_rec = unpack_int4_outlier(p, w_np.shape)

        denom = max(float(np.linalg.norm(w_np)), 1e-12)
        rel_err = float(np.linalg.norm(w_np - w_rec) / denom)
        metrics = {
            "mode": mode,
            "shape": [out_f, in_f],
            "rel_error": rel_err,
            "bytes_before": int(w_t.numel() * w_t.element_size()),
            "bytes_after": mod.storage_bytes(),
            "logical_params": mod.logical_params(),
        }
        if mode == "low_rank_svd":
            metrics["rank"] = int(mod.factor_b.shape[0])
        elif mode in ("int8_outlier", "int4_outlier"):
            metrics["outliers"] = int(mod.out_vals.numel())
        return mod, metrics

    def _reconstruct_weight(self, dtype: torch.dtype) -> torch.Tensor:
        if self.mode == "dense":
            return self.weight.to(dtype)
        if self.mode == "low_rank_svd":
            return self.factor_a.to(dtype) @ self.factor_b.to(dtype)
        if self.mode == "int8_outlier":
            w = self.q_int8.to(dtype) * self.scale.to(dtype)[:, None]
            if self.out_vals.numel():
                w[self.out_rows, self.out_cols] = w[self.out_rows, self.out_cols] + self.out_vals.to(dtype)
            return w
        # int4_outlier
        n_groups = self.scales.shape[1]
        group_cols = n_groups * self.group_size
        low = (self.q_packed & 0x0F).to(torch.int16) - 8
        high = ((self.q_packed >> 4) & 0x0F).to(torch.int16) - 8
        q_full = torch.empty((self.out_features, self.q_packed.shape[1] * 2), dtype=dtype, device=self.q_packed.device)
        q_full[:, 0::2] = low.to(dtype)
        q_full[:, 1::2] = high.to(dtype)
        grouped = q_full[:, :group_cols].view(self.out_features, n_groups, self.group_size)
        w = (grouped * self.scales.to(dtype).unsqueeze(-1)).reshape(self.out_features, group_cols)[:, :self.in_features].clone()
        if self.out_vals.numel():
            w[self.out_rows, self.out_cols] = w[self.out_rows, self.out_cols] + self.out_vals.to(dtype)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.bias.to(x.dtype) if self.bias is not None else None
        if self.mode == "low_rank_svd":
            h = F.linear(x, self.factor_b.to(x.dtype))
            return F.linear(h, self.factor_a.to(x.dtype), b)
        w = self._reconstruct_weight(x.dtype)
        return F.linear(x, w, b)

    def to_linear(self, dtype: torch.dtype = torch.float32) -> nn.Linear:
        """Materialize a standard trainable `nn.Linear` from the stored representation."""
        w = self._reconstruct_weight(dtype)
        lin = nn.Linear(self.in_features, self.out_features, bias=(self.bias is not None),
                        device=w.device, dtype=dtype)
        with torch.no_grad():
            lin.weight.copy_(w)
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.bias.to(dtype))
        return lin

    def logical_params(self) -> int:
        return self.out_features * self.in_features + (self.out_features if self.bias is not None else 0)

    def storage_bytes(self) -> int:
        return sum(int(buf.numel() * buf.element_size()) for buf in self.buffers() if buf is not None)

    def export_payload(self) -> dict[str, Any]:
        # tensors, not numpy arrays: torch.load(weights_only=True) refuses numpy's pickle globals
        bufs = {name: buf.detach().cpu().clone() if buf is not None else None for name, buf in self.named_buffers()}
        return {
            "in_features": self.in_features,
            "out_features": self.out_features,
            "mode": self.mode,
            "group_size": self.group_size,
            "buffers": bufs,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any], device: str | torch.device = "cpu") -> "MatrixLinear":
        bufs = payload["buffers"]
        has_bias = bufs.get("bias") is not None
        mod = cls(payload["in_features"], payload["out_features"], payload["mode"],
                  has_bias=has_bias, group_size=payload.get("group_size", 32))
        for name, arr in bufs.items():
            if name == "bias" and arr is None:
                mod.register_buffer("bias", None)
            elif arr is not None:
                t = arr if isinstance(arr, torch.Tensor) else torch.from_numpy(np.asarray(arr))
                mod.register_buffer(name, t.to(device))
        return mod


# ---------------------------------------------------------------------- MatrixDB WeightBank


class WeightBank:
    """Content-addressed, hash-chained repository of dense and packed model matrices."""

    def __init__(self, db_path: str | Path, entity: str = "tauls"):
        self.path = Path(db_path)
        self.entity = entity
        self.db = MatrixDB(self.path)
        if not self.db.has_entity(self.entity):
            self.db.create_entity(self.entity, {"kind": "tauls_weight_bank", "version": 1})

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "WeightBank":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def verify(self) -> dict:
        return self.db.verify(self.entity)

    def record_event(self, event: str, payload: dict[str, Any]) -> str:
        ev = self.db.append(self.entity, event, payload)
        return ev.hash

    def snapshot_dense(self, model: TAULS, label: str, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Store every 2-D matrix of `model` (dequantized if packed) in MatrixDB and log a ledger event."""
        dense = dequantize_model(model) if _has_packed_layers(model) else model
        digests: dict[str, str] = {}
        with self.db.batch():
            for name, param in dense.named_parameters():
                if param.ndim == 2:
                    arr = np.ascontiguousarray(param.detach().float().cpu().numpy())
                    digests[name] = self.db.put_matrix(arr)
                    self.db.record(self.entity, "weight", arr, layer=name, label=label)
            ev = self.db.append(self.entity, "weights.snapshot", {
                "label": label,
                "model_config": dense.cfg.to_dict(),
                "matrices": len(digests),
                "digests": digests,
                "meta": meta or {},
            })
        return {"label": label, "matrices": len(digests), "digests": digests, "head": ev.hash}

    def snapshot_packed(self, model: TAULS, label: str, quant_report: dict[str, Any],
                        meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Store packed `MatrixLinear` buffers in MatrixDB and log a `weights.quantize` ledger event."""
        digests: dict[str, str] = {}
        with self.db.batch():
            for name, mod in model.named_modules():
                if not isinstance(mod, MatrixLinear):
                    continue
                for bname, buf in mod.named_buffers():
                    if buf is None or buf.ndim == 0 or buf.numel() == 0:
                        continue
                    arr = np.ascontiguousarray(buf.detach().cpu().numpy())
                    key = f"{name}.{bname}"
                    digests[key] = self.db.put_matrix(arr)
                    self.db.record(self.entity, f"packed:{mod.mode}", arr, layer=key, label=label)
            ev = self.db.append(self.entity, "weights.quantize", {
                "label": label,
                "model_config": model.cfg.to_dict(),
                "bytes_before": quant_report.get("bytes_before"),
                "bytes_after": quant_report.get("bytes_after"),
                "compression_ratio": quant_report.get("compression_ratio"),
                "mode_counts": quant_report.get("mode_counts"),
                "mean_rel_error": quant_report.get("mean_rel_error"),
                "digests": digests,
                "meta": meta or {},
            })
        return {"label": label, "buffers": len(digests), "digests": digests, "head": ev.hash}


# ---------------------------------------------------------------------- model-level helpers


def _set_submodule(root: nn.Module, dotted: str, replacement: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], replacement)


def _has_packed_layers(model: nn.Module) -> bool:
    return any(isinstance(m, MatrixLinear) for m in model.modules())


def quantize_model(model: TAULS, policy: QuantPolicy = QuantPolicy(), *, bank: WeightBank | None = None,
                   label: str = "") -> tuple[TAULS, dict[str, Any]]:
    """Replace eligible `nn.Linear` layers with distribution-selected `MatrixLinear` layers."""
    policy.validate()
    base = dequantize_model(model) if _has_packed_layers(model) else copy.deepcopy(model)
    base.eval()
    per_layer: dict[str, dict[str, Any]] = {}
    mode_counts: dict[str, int] = {m: 0 for m in MODES}
    bytes_before = 0
    bytes_after = 0
    rel_errors: list[float] = []

    targets = [(name, mod) for name, mod in list(base.named_modules()) if isinstance(mod, nn.Linear)]
    for name, mod in targets:
        if not policy.quantize_head and (name == "head" or name.endswith(".head")):
            continue
        w_np = mod.weight.detach().float().cpu().numpy()
        prof = analyze_weight_distribution(w_np, energy_target=policy.low_rank_energy)
        mode = choose_call_mode(prof, w_np.shape, policy)
        packed, metrics = MatrixLinear.from_linear(mod, mode, policy)
        _set_submodule(base, name, packed)
        mode_counts[mode] += 1
        bytes_before += metrics["bytes_before"]
        bytes_after += metrics["bytes_after"]
        rel_errors.append(metrics["rel_error"])
        per_layer[name] = {
            **metrics,
            "stability": prof.overall_stability,
            "stable_rank": prof.stable_rank,
            "kurtosis": prof.kurtosis,
            "low_rank_savings": prof.low_rank_savings,
        }

    report: dict[str, Any] = {
        "layers_converted": len(per_layer),
        "mode_counts": {k: v for k, v in mode_counts.items() if v > 0},
        "bytes_before": bytes_before,
        "bytes_after": bytes_after,
        "compression_ratio": (bytes_before / max(1, bytes_after)) if bytes_before else 1.0,
        "mean_rel_error": float(sum(rel_errors) / max(1, len(rel_errors))),
        "per_layer": per_layer,
    }
    if bank is not None:
        bank_info = bank.snapshot_packed(base, label or "quantize", report)
        report["bank_head"] = bank_info["head"]
    return base, report


def dequantize_model(model: TAULS) -> TAULS:
    """Return a copy of `model` with every `MatrixLinear` converted back to a trainable `nn.Linear`."""
    out = copy.deepcopy(model)
    for name, mod in list(out.named_modules()):
        if isinstance(mod, MatrixLinear):
            _set_submodule(out, name, mod.to_linear())
    return out


def save_packed(path: str | Path, model: TAULS, meta: dict[str, Any] | None = None) -> None:
    """Atomically save a `TAULS` model (supporting packed `MatrixLinear` layers) to `path`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = getattr(model, "_orig_mod", model)
    matrix_layers: dict[str, dict[str, Any]] = {}
    prefixes: tuple[str, ...] = ()
    for name, mod in raw.named_modules():
        if isinstance(mod, MatrixLinear):
            matrix_layers[name] = mod.export_payload()
    if matrix_layers:
        prefixes = tuple(f"{n}." for n in matrix_layers)
    state = {
        k: v.detach().cpu()
        for k, v in raw.state_dict().items()
        if not k.startswith(prefixes)
    }
    payload = {
        "format": "kgirl-tauls-packed-v1",
        "model_config": raw.cfg.to_dict(),
        "state": state,
        "matrix_layers": matrix_layers,
        # plain JSON types only (numpy scalars in quant reports would block weights_only loading)
        "meta": json.loads(json.dumps(meta or {}, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))),
    }
    tmp = target.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)


def load_packed(path: str | Path, device: str | torch.device = "cpu") -> tuple[TAULS, dict[str, Any]]:
    """Load either a packed `MatrixLinear` checkpoint or a standard `TAULS` checkpoint."""
    # weights_only: a tampered checkpoint (TAULSBackend hot-reloads whatever lands in `active`) can't run code
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = TAULSConfig.from_dict(ck["model_config"])
    model = TAULS(cfg).to(device)
    if "matrix_layers" not in ck:
        model.load_state_dict(ck["model"])
        return model, ck
    model.load_state_dict(ck["state"], strict=False)
    for name, layer_payload in ck["matrix_layers"].items():
        _set_submodule(model, name, MatrixLinear.from_payload(layer_payload, device=device))
    return model, ck
