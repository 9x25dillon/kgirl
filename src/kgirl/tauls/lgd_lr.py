"""Deterministic Levy-Graft Denoising with a Linear-Response waist.

This module is an adapter layer for the existing TA-ULS training core. It owns the
cross-domain corruption and LGD-LR objective; the model core only needs
lower(input_ids) and upper(hidden) methods.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import chaos


@dataclass(frozen=True)
class LGDLRConfig:
    seq_len: int = 256
    mask_id: int = 3
    p_clean: float = 0.25
    rho_max: float = 0.5
    span_max: int = 64
    p_splice: float = 0.2
    lambda_max: float = 0.5
    w_graft: float = 0.5
    lin_ramp: int = 2000
    max_draws: int = 4096

    def __post_init__(self) -> None:
        if self.seq_len < 2:
            raise ValueError("seq_len must be at least 2")
        if self.mask_id < 0:
            raise ValueError("mask_id must be non-negative")
        if not 0.0 <= self.p_clean <= 1.0:
            raise ValueError("p_clean must be in [0, 1]")
        if not 0.0 <= self.rho_max <= 1.0:
            raise ValueError("rho_max must be in [0, 1]")
        if self.span_max < 1:
            raise ValueError("span_max must be positive")
        if not 0.0 <= self.p_splice <= 1.0:
            raise ValueError("p_splice must be in [0, 1]")
        if not 0.0 <= self.lambda_max <= 1.0:
            raise ValueError("lambda_max must be in [0, 1]")
        if self.w_graft < 0.0:
            raise ValueError("w_graft must be non-negative")
        if self.lin_ramp < 1:
            raise ValueError("lin_ramp must be positive")
        minimum_draws = 3 + 3 * int(self.rho_max * self.seq_len) + 3
        if self.max_draws < minimum_draws:
            raise ValueError("max_draws is too small for the configured corruption budget")


@dataclass
class PairBatch:
    host_inputs: torch.Tensor
    donor_inputs: torch.Tensor
    host_targets: torch.Tensor
    donor_targets: torch.Tensor
    lambda_value: torch.Tensor

    def to(self, device: torch.device | str) -> "PairBatch":
        return PairBatch(
            self.host_inputs.to(device),
            self.donor_inputs.to(device),
            self.host_targets.to(device),
            self.donor_targets.to(device),
            self.lambda_value.to(device),
        )

    @property
    def batch_size(self) -> int:
        return int(self.host_inputs.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.host_inputs.shape[-1])


@dataclass(frozen=True)
class LossParts:
    total: torch.Tensor
    reconstruction: torch.Tensor
    graft: torch.Tensor
    linear: torch.Tensor
    weight_linear: float

    def as_dict(self) -> dict[str, float]:
        return {
            "loss": float(self.total.detach()),
            "reconstruction": float(self.reconstruction.detach()),
            "graft": float(self.graft.detach()),
            "linear": float(self.linear.detach()),
            "weight_linear": self.weight_linear,
        }


def linear_schedule(step: int, ramp: int) -> float:
    if step < 0:
        raise ValueError("step must be non-negative")
    if ramp < 1:
        raise ValueError("ramp must be positive")
    return min(1.0, step / ramp)


class LevyGraftCorruptor:
    def __init__(self, config: LGDLRConfig, seed: float = 0.4123) -> None:
        self.config = config
        self.seed = float(seed)
        lengths = np.arange(1, config.span_max + 1, dtype=np.float64)
        self._cdf = np.cumsum(lengths ** -2)
        self._cdf /= self._cdf[-1]

    def _draws(self, pair_index: int, side: int) -> np.ndarray:
        if pair_index < 0:
            raise ValueError("pair_index must be non-negative")
        stream = chaos.stream_id("lgd-lr", "corruption", side)
        start = pair_index * self.config.max_draws
        return chaos.uniform(self.config.max_draws, self.seed, stream, start=start)

    def sample_lambda(self, pair_index: int) -> float:
        if pair_index < 0:
            raise ValueError("pair_index must be non-negative")
        stream = chaos.stream_id("lgd-lr", "lambda")
        u = float(chaos.uniform(1, self.seed, stream, start=pair_index)[0])
        return self.config.lambda_max * u * u

    def _corrupt(self, host: np.ndarray, donor: np.ndarray, pair_index: int, side: int) -> np.ndarray:
        out = host.copy()
        draws = self._draws(pair_index, side)
        if float(draws[0]) < self.config.p_clean:
            return out

        max_budget = int(self.config.rho_max * host.size)
        budget = int(float(draws[1]) * (max_budget + 1))
        if budget == 0:
            return out

        covered = np.zeros(host.size, dtype=np.bool_)
        cursor = 2
        while int(covered.sum()) < budget:
            if cursor + 2 >= draws.size:
                raise RuntimeError("corruption draw budget exhausted")
            length = int(np.searchsorted(self._cdf, draws[cursor], side="left")) + 1
            length = min(length, host.size)
            start = int(float(draws[cursor + 1]) * (host.size - length + 1))
            end = min(host.size, start + length)
            positions = np.arange(start, end)
            fresh = positions[~covered[positions]]
            if fresh.size:
                if float(draws[cursor + 2]) < self.config.p_splice:
                    out[fresh] = donor[fresh]
                else:
                    out[fresh] = self.config.mask_id
                covered[fresh] = True
            cursor += 3
        return out

    def corrupt_pair(
        self,
        host_x: np.ndarray,
        host_y: np.ndarray,
        donor_x: np.ndarray,
        donor_y: np.ndarray,
        pair_index: int,
    ) -> PairBatch:
        arrays = tuple(np.asarray(value, dtype=np.int64) for value in (host_x, host_y, donor_x, donor_y))
        if any(value.ndim != 1 for value in arrays):
            raise ValueError("each pair member must be a one-dimensional token window")
        if any(value.size != self.config.seq_len for value in arrays):
            raise ValueError("token windows do not match config.seq_len")
        mixed_host = self._corrupt(arrays[0], arrays[2], pair_index, side=0)
        mixed_donor = self._corrupt(arrays[2], arrays[0], pair_index, side=1)
        return PairBatch(
            torch.from_numpy(mixed_host).unsqueeze(0),
            torch.from_numpy(mixed_donor).unsqueeze(0),
            torch.from_numpy(arrays[1].copy()).unsqueeze(0),
            torch.from_numpy(arrays[3].copy()).unsqueeze(0),
            torch.tensor(self.sample_lambda(pair_index), dtype=torch.float32),
        )


def _lambda_view(lambda_value: torch.Tensor | float, reference: torch.Tensor, dims: int) -> torch.Tensor:
    value = torch.as_tensor(lambda_value, device=reference.device, dtype=reference.dtype)
    if value.ndim == 0:
        return value.reshape((1,) + (1,) * (dims - 1))
    if value.ndim == 1:
        return value.reshape((value.shape[0],) + (1,) * (dims - 1))
    raise ValueError("lambda_value must be scalar or one value per batch item")


def lgd_lr_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    logits_m: torch.Tensor,
    targets_a: torch.Tensor,
    targets_b: torch.Tensor,
    lambda_value: torch.Tensor | float,
    step: int,
    config: LGDLRConfig,
) -> LossParts:
    if logits_a.shape != logits_b.shape or logits_a.shape != logits_m.shape:
        raise ValueError("all logits must have the same shape")
    if logits_a.ndim != 3:
        raise ValueError("logits must have shape [batch, sequence, vocabulary]")
    if targets_a.shape != logits_a.shape[:2] or targets_b.shape != logits_a.shape[:2]:
        raise ValueError("targets must have shape [batch, sequence]")

    log_a = F.log_softmax(logits_a.float(), dim=-1)
    log_b = F.log_softmax(logits_b.float(), dim=-1)
    log_m = F.log_softmax(logits_m.float(), dim=-1)
    gather_a = targets_a.to(device=log_a.device, dtype=torch.long).unsqueeze(-1)
    gather_b = targets_b.to(device=log_b.device, dtype=torch.long).unsqueeze(-1)
    nll_a = -log_a.gather(-1, gather_a).squeeze(-1)
    nll_b = -log_b.gather(-1, gather_b).squeeze(-1)
    reconstruction = 0.5 * (nll_a.mean() + nll_b.mean())

    lam = _lambda_view(lambda_value, log_m, 3)
    lam_targets = lam.squeeze(-1)
    mixed_a = -log_m.gather(-1, gather_a).squeeze(-1)
    mixed_b = -log_m.gather(-1, gather_b).squeeze(-1)
    graft = ((1.0 - lam_targets) * mixed_a + lam_targets * mixed_b).mean()

    teacher_a = log_a.exp().detach()
    teacher_b = log_b.exp().detach()
    teacher = ((1.0 - lam) * teacher_a + lam * teacher_b).detach()
    linear = (teacher * (teacher.clamp_min(torch.finfo(teacher.dtype).tiny).log() - log_m)).sum(-1).mean()
    weight_linear = linear_schedule(step, config.lin_ramp)
    total = reconstruction + config.w_graft * graft + weight_linear * linear
    return LossParts(total, reconstruction, graft, linear, weight_linear)


@runtime_checkable
class WaistCore(Protocol):
    def lower(self, input_ids: torch.Tensor) -> torch.Tensor:
        ...

    def upper(self, hidden: torch.Tensor) -> torch.Tensor:
        ...


def mixed_waist_hidden(
    hidden_a: torch.Tensor,
    hidden_b: torch.Tensor,
    lambda_value: torch.Tensor | float,
) -> torch.Tensor:
    if hidden_a.shape != hidden_b.shape:
        raise ValueError("waist streams must have identical shapes")
    lam = _lambda_view(lambda_value, hidden_a, hidden_a.ndim)
    return hidden_a + lam * (hidden_b - hidden_a)


def forward_pair(core: object, pair: PairBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden_a, hidden_b, mixed = forward_hidden_pair(core, pair)
    upper = getattr(core, "upper", None)
    if not callable(upper):
        raise TypeError("LGD-LR core must expose callable lower(input_ids) and upper(hidden) methods")
    return upper(hidden_a), upper(hidden_b), upper(mixed)


def forward_hidden_pair(core: object, pair: PairBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the shared core through the waist without materialising vocabulary logits."""
    lower = getattr(core, "lower", None)
    if not callable(lower):
        raise TypeError("LGD-LR core must expose callable lower(input_ids) and upper(hidden) methods")
    hidden_a = lower(pair.host_inputs)
    hidden_b = lower(pair.donor_inputs)
    if not isinstance(hidden_a, torch.Tensor) or not isinstance(hidden_b, torch.Tensor):
        raise TypeError("LGD-LR lower() methods must return torch.Tensor values")
    mixed = mixed_waist_hidden(hidden_a, hidden_b, pair.lambda_value)
    return hidden_a, hidden_b, mixed


def stack_pairs(pairs: list[PairBatch]) -> PairBatch:
    if not pairs:
        raise ValueError("pairs must not be empty")
    seq_len = pairs[0].seq_len
    if any(pair.seq_len != seq_len for pair in pairs):
        raise ValueError("all pairs must have the same sequence length")
    return PairBatch(
        torch.cat([pair.host_inputs for pair in pairs], dim=0),
        torch.cat([pair.donor_inputs for pair in pairs], dim=0),
        torch.cat([pair.host_targets for pair in pairs], dim=0),
        torch.cat([pair.donor_targets for pair in pairs], dim=0),
        torch.stack([pair.lambda_value.reshape(()) for pair in pairs]),
    )


def forward_loss(
    core: object,
    pair: PairBatch,
    step: int,
    config: LGDLRConfig,
    rows: int = 4096,
) -> LossParts:
    """Compute LGD-LR in bounded vocabulary-logit chunks.

    The three hidden streams stay resident, but each projection is discarded after its
    contribution is added to the autograd graph. This avoids a ``B × S × V`` peak for
    each of the host, donor, and mixed streams.
    """
    if rows < 1:
        raise ValueError("rows must be positive")
    hidden_a, hidden_b, mixed = forward_hidden_pair(core, pair)
    if hidden_a.ndim != 3 or hidden_b.shape != hidden_a.shape or mixed.shape != hidden_a.shape:
        raise ValueError("waist streams must have shape [batch, sequence, hidden]")
    upper = getattr(core, "upper", None)
    if not callable(upper):
        raise TypeError("LGD-LR core must expose callable lower(input_ids) and upper(hidden) methods")

    batch, sequence, width = hidden_a.shape
    flat_a = hidden_a.reshape(-1, width)
    flat_b = hidden_b.reshape(-1, width)
    flat_m = mixed.reshape(-1, width)
    target_a = pair.host_targets.reshape(-1).to(device=hidden_a.device, dtype=torch.long)
    target_b = pair.donor_targets.reshape(-1).to(device=hidden_a.device, dtype=torch.long)
    lam = _lambda_view(pair.lambda_value, hidden_a, 3).expand(batch, sequence, 1).reshape(-1, 1)
    n = flat_a.shape[0]
    reconstruction_sum = hidden_a.new_zeros((), dtype=torch.float32)
    graft_sum = hidden_a.new_zeros((), dtype=torch.float32)
    linear_sum = hidden_a.new_zeros((), dtype=torch.float32)

    def chunk_sums(a, b, mixed_hidden, ta, tb, lam_chunk):
        lam_values = lam_chunk.reshape(-1, 1)
        lam_rows = lam_values[:, 0]
        log_a = F.log_softmax(upper(a).float(), dim=-1)
        log_b = F.log_softmax(upper(b).float(), dim=-1)
        log_m = F.log_softmax(upper(mixed_hidden).float(), dim=-1)
        reconstruction = -0.5 * (log_a.gather(-1, ta).sum() + log_b.gather(-1, tb).sum())
        mixed_a = -log_m.gather(-1, ta).squeeze(-1)
        mixed_b = -log_m.gather(-1, tb).squeeze(-1)
        graft = ((1.0 - lam_rows) * mixed_a + lam_rows * mixed_b).sum()
        teacher_a = log_a.exp().detach()
        teacher_b = log_b.exp().detach()
        teacher = ((1.0 - lam_values) * teacher_a + lam_values * teacher_b).detach()
        linear = (teacher * (teacher.clamp_min(torch.finfo(teacher.dtype).tiny).log() - log_m)).sum()
        return reconstruction, graft, linear

    for start in range(0, n, rows):
        end = min(n, start + rows)
        ta = target_a[start:end].unsqueeze(-1)
        tb = target_b[start:end].unsqueeze(-1)
        reconstruction, graft, linear = checkpoint(
            chunk_sums,
            flat_a[start:end],
            flat_b[start:end],
            flat_m[start:end],
            ta,
            tb,
            lam[start:end],
            use_reentrant=False,
        )
        reconstruction_sum = reconstruction_sum + reconstruction
        graft_sum = graft_sum + graft
        linear_sum = linear_sum + linear

    reconstruction = reconstruction_sum / n
    graft = graft_sum / n
    linear = linear_sum / n
    weight_linear = linear_schedule(step, config.lin_ramp)
    total = reconstruction + config.w_graft * graft + weight_linear * linear
    return LossParts(total, reconstruction, graft, linear, weight_linear)


__all__ = [
    "LGDLRConfig",
    "LevyGraftCorruptor",
    "LossParts",
    "PairBatch",
    "WaistCore",
    "forward_pair",
    "forward_hidden_pair",
    "forward_loss",
    "lgd_lr_loss",
    "linear_schedule",
    "mixed_waist_hidden",
    "stack_pairs",
]
