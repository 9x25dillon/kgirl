"""Deterministic mathematical primitives for SEQUENCE-MoE (eos_moe).

Implements:
  - Exact dyadic probability validation and entropy computation via Fraction
  - Canonical JSON sealing and holographic boundary manifests
  - Entropy governor (complete / frozen / heat_death / alive + gate agreement)
  - Feigenbaum annealer + bifurcation ratio verification + ChaosRNG integration
  - CRT prime addressing (arithmetic mirror of RoPE geometric clocks)
  - High-dimensional concentration guard (z = cos * sqrt(d))

Zero imports of Python `random` or `numpy.random`.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any, Iterable, Sequence

import numpy as np

from kgirl.evolve.chaos import ChaosRNG

from .constants import (
    ANNEAL_CHECKPOINTS,
    CRT_MOD,
    FEIGENBAUM_BIFURCATION_POINTS,
    FEIGENBAUM_DELTA,
    HIDDEN,
    IM_END,
    IM_START,
    LOG2_VOCAB,
    PRIMES,
    ROPE_BASE,
    ROTARY_PAIRS,
    rope_period,
)


# ---------------------------------------------------------------------------
# Exact dyadic probability & entropy arithmetic
# ---------------------------------------------------------------------------

def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def parse_dyadic_probs(probs: Iterable[int | float | str | Fraction]) -> tuple[Fraction, ...]:
    """Parse probabilities as exact Fractions and assert dyadic denominators summing to 1."""
    fracs = tuple(Fraction(p) for p in probs)
    if not fracs:
        raise ValueError("probability distribution cannot be empty")
    total = Fraction(0)
    for f in fracs:
        if f <= 0:
            raise ValueError(f"dyadic probabilities must be positive, got {f}")
        if not _is_power_of_two(f.denominator):
            raise ValueError(f"non-dyadic denominator in {f} (must be a power of 2)")
        total += f
    if total != Fraction(1, 1):
        raise ValueError(f"probabilities must sum to exactly 1, got {total}")
    return fracs


def is_pure_power_of_two_dist(probs: Iterable[int | float | str | Fraction]) -> bool:
    """Return True if every reduced probability is of the form 1 / 2^k."""
    fracs = parse_dyadic_probs(probs)
    return all(f.numerator == 1 for f in fracs)


def exact_pure_dyadic_entropy(probs: Iterable[int | float | str | Fraction]) -> Fraction:
    """Exact rational entropy in bits for distributions where every p_i = 2^{-k_i}."""
    fracs = parse_dyadic_probs(probs)
    h = Fraction(0)
    for f in fracs:
        if f.numerator != 1:
            raise ValueError(
                f"probability {f} is dyadic-rational but not a pure power of two; "
                "use dyadic_entropy_bits() for general dyadic rationals"
            )
        k = f.denominator.bit_length() - 1
        h += f * k
    return h


def dyadic_entropy_bits(probs: Iterable[int | float | str | Fraction]) -> float:
    """Exact dyadic-rational Shannon entropy in bits via Fraction numerator/denominator.

    For p_i = n_i / 2^{k_i}:
        -p_i * log2(n_i / 2^{k_i}) = p_i * (k_i - log2(n_i))
    When every n_i == 1, this equals float(exact_pure_dyadic_entropy(probs)).
    """
    fracs = parse_dyadic_probs(probs)
    if all(f.numerator == 1 for f in fracs):
        return float(exact_pure_dyadic_entropy(fracs))
    total = 0.0
    for f in fracs:
        k = f.denominator.bit_length() - 1
        total += float(f) * (k - math.log2(f.numerator))
    return total


def dyadic_entropy_symbolic(probs: Iterable[int | float | str | Fraction]) -> str:
    """Return exact symbolic representation of the dyadic entropy."""
    fracs = parse_dyadic_probs(probs)
    if all(f.numerator == 1 for f in fracs):
        exact = exact_pure_dyadic_entropy(fracs)
        return str(exact)
    terms: list[str] = []
    for f in fracs:
        k = f.denominator.bit_length() - 1
        if f.numerator == 1:
            terms.append(f"({f})*{k}")
        else:
            terms.append(f"({f})*({k}-log2({f.numerator}))")
    return " + ".join(terms)


def shannon_entropy_bits(probs: Sequence[float | Fraction | str]) -> float:
    """Compute Shannon entropy H(p) = -sum p_i log2(p_i) in bits.

    Uses exact dyadic arithmetic when all positive entries are dyadic rationals summing to 1.
    """
    if not probs:
        raise ValueError("empty distribution")
    try:
        pos = [p for p in probs if Fraction(p) > 0]
        if pos and sum(Fraction(p) for p in pos) == Fraction(1, 1):
            if all(_is_power_of_two(Fraction(p).denominator) for p in pos):
                return dyadic_entropy_bits(pos)
    except (ValueError, TypeError, OverflowError):
        pass
    vals = [float(p) for p in probs if float(p) > 0.0]
    if not vals:
        raise ValueError("no positive probabilities")
    s = sum(vals)
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"probabilities must sum to 1, got {s}")
    return float(-sum((p / s) * math.log2(p / s) for p in vals))


# ---------------------------------------------------------------------------
# Canonical JSON & holographic boundary sealing
# ---------------------------------------------------------------------------

def canon_bytes(obj: Any) -> bytes:
    """Deterministic canonical JSON serialization (sort_keys, compact separators, UTF-8)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def seal_record(obj: Any) -> dict[str, Any]:
    """Compute content seal {sha256, n_bytes} over canonical JSON."""
    raw = canon_bytes(obj)
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "n_bytes": len(raw),
    }


def build_manifest(records: Sequence[dict[str, Any]], metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build holographic boundary leaf manifest + root seal.

    Each leaf verifies its bulk record without storing the bulk payload:
      {dim, space, sha256, n_bytes, entropy_bits, evidence}
    """
    leaves: list[dict[str, Any]] = []
    for rec in records:
        s = seal_record(rec)
        evidence = {
            "fact": rec.get("fact_evidence", "L1"),
            "estimate": rec.get("estimate_evidence", "L2"),
            "next_token": rec.get("next_token_evidence", "L3"),
        }
        leaves.append({
            "record_id": rec.get("record_id"),
            "dim": rec["dim"],
            "space": rec["space"],
            "sha256": s["sha256"],
            "n_bytes": s["n_bytes"],
            "entropy_bits": rec["entropy_bits"],
            "evidence": evidence,
        })
    root = seal_record(leaves)
    manifest: dict[str, Any] = {
        "schema": "kgirl-eos-moe-manifest-v1",
        "record_count": len(leaves),
        "root_sha256": root["sha256"],
        "root_n_bytes": root["n_bytes"],
        "leaves": leaves,
    }
    if metadata:
        manifest["metadata"] = metadata
    return manifest


def verify_manifest(records: Sequence[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify every bulk record against the boundary leaf manifest and root seal."""
    leaves = manifest.get("leaves", [])
    errors: list[str] = []
    if len(records) != len(leaves):
        errors.append(f"record count mismatch: bulk={len(records)} manifest={len(leaves)}")
    for idx, (rec, leaf) in enumerate(zip(records, leaves)):
        actual = seal_record(rec)
        if actual["sha256"] != leaf.get("sha256"):
            errors.append(f"leaf[{idx}] sha256 mismatch: expected {leaf.get('sha256')} got {actual['sha256']}")
        if actual["n_bytes"] != leaf.get("n_bytes"):
            errors.append(f"leaf[{idx}] n_bytes mismatch: expected {leaf.get('n_bytes')} got {actual['n_bytes']}")
        if rec.get("dim") != leaf.get("dim") or rec.get("space") != leaf.get("space"):
            errors.append(f"leaf[{idx}] dim/space mismatch")
    recomputed_root = seal_record(leaves)
    if recomputed_root["sha256"] != manifest.get("root_sha256"):
        errors.append(
            f"root sha256 mismatch: expected {manifest.get('root_sha256')} got {recomputed_root['sha256']}"
        )
    return {
        "ok": len(errors) == 0,
        "checked_leaves": min(len(records), len(leaves)),
        "root_sha256": recomputed_root["sha256"],
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Entropy Governor
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GovernorBands:
    """Configurable entropy governor bands (calibrated on corpus, never hardcoded as physics)."""
    h_max: float = LOG2_VOCAB
    heat_ratio: float = 0.95
    h_min_alive: float = 0.0
    h_slowing_upper: float = 0.75
    h_ending_upper: float = 0.35
    h_almost_still_upper: float = 0.12
    h_dispersing_lower: float = 2.0
    calibrated_from: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EntropyGovernor:
    """Classify distributions into {complete, frozen, heat_death, alive} and measure gate agreement."""

    def __init__(self, bands: GovernorBands | None = None):
        self.bands = bands or GovernorBands()

    @classmethod
    def calibrate_from_corpus(
        cls,
        records: Sequence[dict[str, Any]],
        label: str = "corpus",
        h_max: float = LOG2_VOCAB,
        heat_ratio: float = 0.95,
    ) -> "EntropyGovernor":
        """Calibrate empirical trajectory bands from non-zero entropies of a corpus."""
        nz = sorted(float(r["entropy_bits"]) for r in records if float(r["entropy_bits"]) > 0.0)
        if not nz:
            bands = GovernorBands(h_max=h_max, heat_ratio=heat_ratio, calibrated_from=f"{label}:empty")
            return cls(bands)
        arr = np.asarray(nz, dtype=np.float64)
        bands = GovernorBands(
            h_max=h_max,
            heat_ratio=heat_ratio,
            h_min_alive=float(arr[0]),
            h_almost_still_upper=float(np.quantile(arr, 0.20)),
            h_ending_upper=float(np.quantile(arr, 0.45)),
            h_slowing_upper=float(np.quantile(arr, 0.70)),
            h_dispersing_lower=float(np.quantile(arr, 0.90)),
            calibrated_from=f"{label}:n={len(nz)}",
        )
        return cls(bands)

    def classify(self, probs: Sequence[float | Fraction | str], chosen_token: int) -> str:
        """Four-state governor classification: complete / frozen / heat_death / alive."""
        h = shannon_entropy_bits(probs)
        if h == 0.0:
            return "complete" if int(chosen_token) == IM_END else "frozen"
        if h >= self.bands.heat_ratio * self.bands.h_max:
            return "heat_death"
        return "alive"

    def classify_trajectory(
        self,
        probs: Sequence[float | Fraction | str],
        chosen_token: int,
        direction: str = "descending",
    ) -> str:
        """Extended trajectory state label over the living band and boundary states."""
        h = shannon_entropy_bits(probs)
        if h == 0.0:
            if int(chosen_token) == IM_END:
                return "complete"
            if int(chosen_token) == IM_START and direction == "ascending":
                return "seeded"
            return "frozen"
        if h >= self.bands.heat_ratio * self.bands.h_max:
            return "heat_death"
        if h >= self.bands.h_dispersing_lower:
            return "dispersing"
        if h <= self.bands.h_almost_still_upper:
            return "almost still"
        if h <= self.bands.h_ending_upper:
            return "ending"
        if h <= self.bands.h_slowing_upper:
            return "slowing"
        return "alive"

    @staticmethod
    def gate_agreement(gate_probs: Sequence[float] | np.ndarray) -> float:
        """Expert gate agreement A_t = 1 - H(p_gate) / log2(K) in [0, 1]."""
        p = np.asarray(gate_probs, dtype=np.float64)
        k = int(p.size)
        if k < 2:
            return 1.0
        s = float(p.sum())
        if s <= 0.0:
            raise ValueError("gate_probs must have positive sum")
        p = p / s
        h = float(-np.sum(np.where(p > 0.0, p * np.log2(np.clip(p, 1e-300, 1.0)), 0.0)))
        return float(max(0.0, min(1.0, 1.0 - h / math.log2(k))))


# ---------------------------------------------------------------------------
# Feigenbaum Annealer & ChaosRNG helpers
# ---------------------------------------------------------------------------

def chaos_logistic_stream(seed: float, n: int, r: float = 4.0) -> list[float]:
    """Direct logistic-map iterate x_{t+1} = r * x_t * (1 - x_t) (deterministic float64).

    Note: for long streams, prefer kgirl.evolve.chaos.ChaosRNG (64-lane Weyl-guarded).
    """
    if not (0.0 < seed < 1.0):
        raise ValueError(f"seed must be in (0, 1), got {seed}")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    x = float(seed)
    out: list[float] = []
    for _ in range(n):
        x = r * x * (1.0 - x)
        out.append(x)
    return out


class FeigenbaumAnnealer:
    """Exploration -> convergence schedule over Feigenbaum period-doubling checkpoints."""

    def __init__(self, checkpoints: Sequence[float] = ANNEAL_CHECKPOINTS):
        if len(checkpoints) < 2:
            raise ValueError("need at least 2 annealing checkpoints")
        self.checkpoints = tuple(float(c) for c in checkpoints)

    def r_at(self, step: int, total_steps: int) -> float:
        """Map training step in [0, total_steps) onto the checkpoint schedule."""
        if total_steps <= 1:
            return self.checkpoints[-1]
        frac = max(0.0, min(1.0, step / float(total_steps - 1)))
        idx = min(len(self.checkpoints) - 1, int(frac * len(self.checkpoints)))
        return self.checkpoints[idx]

    def learning_rate(self, base_lr: float, step: int, total_steps: int, min_scale: float = 0.1) -> float:
        """Convert current checkpoint r in [2.9, 4.0] into a deterministic LR scale."""
        r = self.r_at(step, total_steps)
        r_hi, r_lo = max(self.checkpoints), min(self.checkpoints)
        span = max(1e-9, r_hi - r_lo)
        norm = (r - r_lo) / span  # 1.0 at chaos (4.0), 0.0 at fixed point (2.9)
        return float(base_lr * (min_scale + (1.0 - min_scale) * norm))

    @staticmethod
    def verify_bifurcation_ratios(
        points: Sequence[float] = FEIGENBAUM_BIFURCATION_POINTS,
    ) -> dict[str, Any]:
        """Compute successive ratios (r_n - r_{n-1}) / (r_{n+1} - r_n) approaching delta=4.6692."""
        ratios: list[float] = []
        for i in range(1, len(points) - 1):
            num = points[i] - points[i - 1]
            den = points[i + 1] - points[i]
            ratios.append(num / den)
        final_error = abs(ratios[-1] - FEIGENBAUM_DELTA)
        return {
            "ratios": [round(val, 4) for val in ratios],
            "raw_ratios": ratios,
            "target_delta": FEIGENBAUM_DELTA,
            "final_abs_error": final_error,
            "converged": final_error < 1e-3,
            "evidence": "L0",
        }

    @staticmethod
    def make_rng(seed: float = 0.4123, lanes: int = 64, decimate: int = 3) -> ChaosRNG:
        """Create kgirl's hardened r=4 ChaosRNG for deterministic augmentation/init."""
        return ChaosRNG(seed=seed, lanes=lanes, decimate=decimate)


# ---------------------------------------------------------------------------
# CRT Prime Addressing (arithmetic mirror of RoPE geometric clocks)
# ---------------------------------------------------------------------------

def crt_encode(address: int, primes: Sequence[int] = PRIMES) -> tuple[int, ...]:
    """Encode integer address -> tuple of prime residues (a mod p_1, ..., a mod p_k)."""
    if address < 0:
        raise ValueError(f"CRT address must be non-negative, got {address}")
    return tuple(int(address % p) for p in primes)


def crt_decode(residues: Sequence[int], primes: Sequence[int] = PRIMES) -> int:
    """Reconstruct unique address modulo prod(primes) via Chinese Remainder Theorem."""
    if len(residues) != len(primes):
        raise ValueError(f"expected {len(primes)} residues, got {len(residues)}")
    mod = math.prod(primes)
    acc = 0
    for r, p in zip(residues, primes):
        if not (0 <= int(r) < p):
            raise ValueError(f"residue {r} out of range [0, {p})")
        m_i = mod // p
        acc += int(r) * m_i * pow(m_i, -1, p)
    return int(acc % mod)


class CRTPrimeAddress:
    """Prime-clock addressing over first 12 primes (mod 7,420,738,134,810)."""

    def __init__(self, primes: Sequence[int] = PRIMES):
        self.primes = tuple(int(p) for p in primes)
        self.modulus = math.prod(self.primes)

    def encode(self, address: int) -> tuple[int, ...]:
        return crt_encode(address, self.primes)

    def decode(self, residues: Sequence[int]) -> int:
        return crt_decode(residues, self.primes)

    def assert_roundtrip(self, address: int) -> bool:
        expected = int(address) % self.modulus
        res = self.encode(expected)
        reconstructed = self.decode(res)
        if reconstructed != expected:
            raise AssertionError(f"CRT roundtrip failed: {expected} -> {res} -> {reconstructed}")
        return True

    def phase_vector(self, address: int) -> np.ndarray:
        """Project CRT prime residues onto unit-circle sin/cos features (2*len(primes) dims)."""
        residues = self.encode(address)
        feats: list[float] = []
        for r, p in zip(residues, self.primes):
            angle = 2.0 * math.pi * (r / float(p))
            feats.append(math.cos(angle))
            feats.append(math.sin(angle))
        return np.asarray(feats, dtype=np.float64)

    @staticmethod
    def rope_periods(rotary_pairs: int = ROTARY_PAIRS, base: float = ROPE_BASE) -> list[float]:
        """Geometric RoPE periods across all rotary pairs."""
        return [rope_period(i, rotary_pairs=rotary_pairs, base=base) for i in range(rotary_pairs)]


# ---------------------------------------------------------------------------
# Concentration Guard (z = cos * sqrt(d))
# ---------------------------------------------------------------------------

class ConcentrationGuard:
    """Detect embedding corruption / low-rank collapse via high-dimensional concentration."""

    def __init__(self, dim: int = HIDDEN, rel_tolerance: float = 0.50):
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}")
        self.dim = int(dim)
        self.expected_sd = 1.0 / math.sqrt(self.dim)
        self.rel_tolerance = float(rel_tolerance)

    def similarity_z(self, cos_sim: float) -> float:
        """Standardized cosine similarity z = cos * sqrt(d)."""
        return float(cos_sim) * math.sqrt(self.dim)

    def check_embeddings(self, vectors: np.ndarray) -> dict[str, Any]:
        """Measure off-diagonal pairwise cosine SD vs theoretical 1/sqrt(d).

        Flags:
          - collapsed / low-rank / anisotropic if empirical SD > expected_sd * (1 + rel_tolerance)
            or mean |cos| > 3 * expected_sd
          - degenerate / zero-norm vectors
        """
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError(f"expected 2D matrix with >= 2 rows, got shape {arr.shape}")
        n, d = arr.shape
        expected_sd = 1.0 / math.sqrt(d)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        zero_rows = int(np.sum(norms.squeeze(-1) <= 1e-12))
        if zero_rows > 0:
            return {
                "healthy": False,
                "flag": "zero_norm_embeddings",
                "n_vectors": n,
                "dim": d,
                "zero_rows": zero_rows,
                "expected_sd": expected_sd,
                "observed_sd": float("nan"),
                "mean_abs_cos": float("nan"),
                "max_abs_z": float("nan"),
            }
        unit = arr / norms
        gram = unit @ unit.T
        mask = ~np.eye(n, dtype=bool)
        off = gram[mask]
        obs_sd = float(np.std(off))
        mean_abs_cos = float(np.mean(np.abs(off)))
        max_abs_z = float(np.max(np.abs(off)) * math.sqrt(d))
        rel_dev = abs(obs_sd - expected_sd) / expected_sd

        flag = "ok"
        if obs_sd > expected_sd * (1.0 + self.rel_tolerance) or mean_abs_cos > 3.0 * expected_sd:
            flag = "low_rank_or_anisotropic_collapse"
        elif obs_sd < expected_sd * max(0.0, 1.0 - self.rel_tolerance):
            flag = "over_orthogonal_or_degenerate"

        return {
            "healthy": flag == "ok",
            "flag": flag,
            "n_vectors": n,
            "dim": d,
            "expected_sd": expected_sd,
            "observed_sd": obs_sd,
            "relative_sd_deviation": rel_dev,
            "mean_abs_cos": mean_abs_cos,
            "max_abs_z": max_abs_z,
        }
