"""Tier-A Retrieval-MoE router for SEQUENCE-MoE (eos_moe).

Properties:
  - CPU-only, pure NumPy + stdlib + kgirl.evolve.chaos.ChaosRNG (no random/np.random)
  - Base weights stay byte-identical; only tiny softmax router weights live in PrimeMatrixStore
  - Gating over K=5 lens experts (time, direction, motion, pattern, frequency)
  - Feigenbaum-annealed deterministic gradient descent
  - Entropy governor reports gate agreement A_t = 1 - H(p_gate) / log2(K)
  - Concentration guard checks record embedding geometry (z = cos * sqrt(d))
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from kgirl.evolve.chaos import ChaosRNG

from .constants import HIDDEN, IM_END, IM_START
from .corpus import LENSES
from .math_core import (
    ConcentrationGuard,
    CRTPrimeAddress,
    EntropyGovernor,
    FeigenbaumAnnealer,
    seal_record,
)

# Lens cue lexicons used purely for deterministic feature extraction (never leaks ground-truth label directly)
_LENS_LEXICON: dict[str, tuple[str, ...]] = {
    "time": ("time", "still", "until", "eos", "bos", "keep-alive", "light", "clock", "complete", "seeded", "boundary"),
    "direction": ("residual", "shell", "unit", "ball", "cosine", "width", "descending", "ascending", "space", "stream"),
    "motion": ("moving", "walk", "polya", "return", "attention", "cache", "drifts", "starts", "stops", "lattice"),
    "pattern": ("feigenbaum", "attractor", "layer", "agreeing", "bifurcation", "anneal", "logistic", "volume", "peak", "delta"),
    "frequency": ("rope", "rotary", "prime", "crt", "coprime", "debye", "period", "torus", "phase", "clocks", "aliasing"),
}

_STATE_SCORE: dict[str, float] = {
    "complete": 0.0,
    "seeded": 0.0,
    "almost still": 0.15,
    "ending": 0.30,
    "slowing": 0.50,
    "alive": 0.75,
    "dispersing": 1.0,
}

# Fixed feature width: 4 scalar + 5 lens lexical + 16 hashed n-gram + 24 CRT phase + 1 bias = 50
FEATURE_DIM: int = 50
EMBED_DIM: int = 64


def _dim_norm(dim: int | str) -> float:
    if isinstance(dim, str) and dim.lower() == "inf":
        return 1.25
    val = max(0.0, float(dim))
    return math.log2(val + 1.0) / math.log2(HIDDEN + 1.0)


def _hashed_text_features(text: str, n_buckets: int = 16) -> np.ndarray:
    """Deterministic signed feature hashing over lowercased words."""
    vec = np.zeros(n_buckets, dtype=np.float64)
    tokens = [tok.strip(".,;:!?()[]{}<>|/\"'") for tok in text.lower().split()]
    for tok in tokens:
        if not tok:
            continue
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        bucket = digest[0] % n_buckets
        sign = 1.0 if (digest[1] & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


def _lens_cue_features(text: str) -> np.ndarray:
    lower = text.lower()
    counts = np.zeros(len(LENSES), dtype=np.float64)
    for idx, lens in enumerate(LENSES):
        counts[idx] = sum(1.0 for kw in _LENS_LEXICON[lens] if kw in lower)
    total = float(counts.sum())
    return counts / total if total > 0.0 else counts


def extract_query_features(
    *,
    entropy_bits: float,
    dim: int | str,
    direction: str,
    text: str,
    crt_address: int,
    state: str = "alive",
    crt: CRTPrimeAddress | None = None,
) -> np.ndarray:
    """Build deterministic 50-dim feature vector from unlabeled query observables."""
    crt_addr = crt or CRTPrimeAddress()
    scalars = np.array(
        [
            float(entropy_bits) / 4.0,
            _dim_norm(dim),
            1.0 if direction == "ascending" else -1.0,
            _STATE_SCORE.get(state, 0.5),
        ],
        dtype=np.float64,
    )
    lens_cues = _lens_cue_features(text)
    hashed = _hashed_text_features(text, n_buckets=16)
    phase = crt_addr.phase_vector(int(crt_address))  # 24 dims
    bias = np.array([1.0], dtype=np.float64)
    feat = np.concatenate([scalars, lens_cues, hashed, phase, bias])
    assert feat.shape == (FEATURE_DIM,)
    return feat


def extract_record_features(record: dict[str, Any], crt: CRTPrimeAddress | None = None) -> np.ndarray:
    """Extract unlabeled routing features from a sealed corpus record."""
    text = f"{record.get('space', '')} {record.get('fact', '')} {record.get('prompt', '')}"
    return extract_query_features(
        entropy_bits=float(record["entropy_bits"]),
        dim=record["dim"],
        direction=str(record["direction"]),
        text=text,
        crt_address=int(record["crt_address"]),
        state=str(record.get("state", "alive")),
        crt=crt,
    )


def _deterministic_record_embedding(record: dict[str, Any], dim: int = EMBED_DIM) -> np.ndarray:
    """Build a deterministic near-isotropic unit embedding per record via ChaosRNG seeded by record seal."""
    rec_hash = seal_record(record)["sha256"]
    seed_int = int(rec_hash[:12], 16)
    seed = 0.05 + 0.9 * ((seed_int % 1_000_003) / 1_000_003.0)
    rng = ChaosRNG(seed=seed, lanes=64, decimate=3)
    vec = np.asarray(rng.normal(dim), dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


@dataclass
class RouteResult:
    selected_expert: str
    expert_index: int
    gate_probs: dict[str, float]
    gate_agreement: float
    governor_state: str
    top_records: list[dict[str, Any]]


class RetrievalMoERouter:
    """Tier-A deterministic Retrieval-MoE over sealed corpus records.

    Five lens experts partition the corpus by conjugate lens (`time`, `direction`,
    `motion`, `pattern`, `frequency`). A tiny ChaosRNG-initialized softmax router
    maps query observables -> expert probabilities, annealed via Feigenbaum checkpoints.
    """

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        seed: float = 0.4123,
        lenses: Sequence[str] = LENSES,
    ):
        self.records = list(records)
        self.lenses = tuple(lenses)
        self.lens_to_idx = {name: i for i, name in enumerate(self.lenses)}
        self.seed = float(seed)
        self.crt = CRTPrimeAddress()
        self.governor = EntropyGovernor.calibrate_from_corpus(self.records, label="tier-a-router")
        self.annealer = FeigenbaumAnnealer()
        self.guard = ConcentrationGuard(dim=EMBED_DIM)

        # Tiny softmax router weights initialized via ChaosRNG (zero np.random)
        rng = self.annealer.make_rng(seed=self.seed)
        self.W_gate: np.ndarray = np.asarray(rng.normal((len(self.lenses), FEATURE_DIM)), dtype=np.float64) * 0.05
        self.b_gate: np.ndarray = np.zeros(len(self.lenses), dtype=np.float64)

        # Precompute corpus feature matrix + deterministic record embeddings + expert buckets
        self._X_corpus = np.stack([extract_record_features(r, self.crt) for r in self.records], axis=0)
        self._E_corpus = np.stack([_deterministic_record_embedding(r, EMBED_DIM) for r in self.records], axis=0)
        self._expert_indices: dict[int, list[int]] = {i: [] for i in range(len(self.lenses))}
        for idx, rec in enumerate(self.records):
            lens = str(rec["lens"])
            if lens in self.lens_to_idx:
                self._expert_indices[self.lens_to_idx[lens]].append(idx)

    def embedding_health(self) -> dict[str, Any]:
        """Run ConcentrationGuard on the corpus embedding bank."""
        return self.guard.check_embeddings(self._E_corpus)

    def parameters(self) -> dict[str, np.ndarray]:
        return {
            "W_gate": self.W_gate.copy(),
            "b_gate": self.b_gate.copy(),
        }

    def load_parameters(self, params: dict[str, np.ndarray]) -> None:
        self.W_gate = np.asarray(params["W_gate"], dtype=np.float64).copy()
        self.b_gate = np.asarray(params["b_gate"], dtype=np.float64).copy()

    def fit(
        self,
        train_indices: Sequence[int] | None = None,
        steps: int = 240,
        base_lr: float = 0.35,
        l2_reg: float = 1e-3,
    ) -> dict[str, Any]:
        """Train softmax router with deterministic Feigenbaum-annealed full-batch GD."""
        idxs = list(range(len(self.records))) if train_indices is None else list(train_indices)
        X = self._X_corpus[idxs]
        y = np.array([self.lens_to_idx[str(self.records[i]["lens"])] for i in idxs], dtype=np.int64)
        n = len(idxs)
        k = len(self.lenses)
        Y_oh = np.zeros((n, k), dtype=np.float64)
        Y_oh[np.arange(n), y] = 1.0

        loss_start = 0.0
        loss_end = 0.0
        for step in range(steps):
            logits = X @ self.W_gate.T + self.b_gate
            probs = _softmax(logits)
            loss = float(-np.mean(np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0))))
            if step == 0:
                loss_start = loss
            loss_end = loss

            diff = (probs - Y_oh) / float(n)
            grad_W = diff.T @ X + l2_reg * self.W_gate
            grad_b = np.sum(diff, axis=0)
            lr = self.annealer.learning_rate(base_lr=base_lr, step=step, total_steps=steps)
            self.W_gate -= lr * grad_W
            self.b_gate -= lr * grad_b

        preds = np.argmax(X @ self.W_gate.T + self.b_gate, axis=1)
        train_acc = float(np.mean(preds == y))
        return {
            "steps": steps,
            "n_train": n,
            "loss_start": round(loss_start, 6),
            "loss_end": round(loss_end, 6),
            "train_accuracy": round(train_acc, 6),
            "weights_sha256": seal_record({
                "W_gate": np.round(self.W_gate, 12).tolist(),
                "b_gate": np.round(self.b_gate, 12).tolist(),
            })["sha256"],
        }

    def route_features(
        self,
        feat: np.ndarray,
        top_k: int = 3,
        use_baseline: bool = False,
    ) -> RouteResult:
        """Route a 50-dim query feature vector to an expert and retrieve top-k sealed records."""
        if use_baseline:
            # Untrained uniform-prior baseline: no learned gate weights, uniform probs, hash tie-break
            p_gate = np.full(len(self.lenses), 1.0 / len(self.lenses), dtype=np.float64)
            # Deterministic baseline picks expert purely by quantized entropy bin (no learned lens routing)
            e_idx = int(abs(round(float(feat[0]) * 100.0))) % len(self.lenses)
        else:
            logits = self.W_gate @ feat + self.b_gate
            p_gate = _softmax(logits)
            e_idx = int(np.argmax(p_gate))

        agreement = self.governor.gate_agreement(p_gate)
        gov_state = self.governor.classify(p_gate.tolist(), chosen_token=IM_END if e_idx == 0 else IM_START)

        # Retrieve top-k records inside the selected expert bucket by cosine similarity on query features
        bucket = self._expert_indices.get(e_idx) or list(range(len(self.records)))
        cand_X = self._X_corpus[bucket]
        f_norm = float(np.linalg.norm(feat))
        c_norms = np.linalg.norm(cand_X, axis=1)
        denom = np.maximum(c_norms * max(f_norm, 1e-12), 1e-12)
        sims = (cand_X @ feat) / denom
        order = np.argsort(-sims, kind="stable")[: max(1, top_k)]

        top_records: list[dict[str, Any]] = []
        for rank_idx in order:
            rec_i = bucket[int(rank_idx)]
            rec = self.records[rec_i]
            cos_val = float(sims[int(rank_idx)])
            top_records.append({
                "record_id": rec["record_id"],
                "lens": rec["lens"],
                "dim": rec["dim"],
                "direction": rec["direction"],
                "entropy_bits": rec["entropy_bits"],
                "state": rec["state"],
                "crt_address": rec["crt_address"],
                "cosine_sim": round(cos_val, 6),
                "z_score": round(cos_val * math.sqrt(FEATURE_DIM), 4),
            })

        return RouteResult(
            selected_expert=self.lenses[e_idx],
            expert_index=e_idx,
            gate_probs={name: round(float(p), 6) for name, p in zip(self.lenses, p_gate)},
            gate_agreement=round(agreement, 6),
            governor_state=gov_state,
            top_records=top_records,
        )

    def route_query(
        self,
        *,
        entropy_bits: float,
        dim: int | str,
        direction: str,
        text: str,
        crt_address: int,
        state: str = "alive",
        top_k: int = 3,
        use_baseline: bool = False,
    ) -> RouteResult:
        feat = extract_query_features(
            entropy_bits=entropy_bits,
            dim=dim,
            direction=direction,
            text=text,
            crt_address=crt_address,
            state=state,
            crt=self.crt,
        )
        return self.route_features(feat, top_k=top_k, use_baseline=use_baseline)


def make_heldout_synthetic_folds(
    records: Sequence[dict[str, Any]],
    shadow_n: int = 6,
    seed: float = 0.7183,
) -> list[dict[str, Any]]:
    """Build `shadow_n` deterministic train/held-out-query folds using ChaosRNG.

    Held-out queries perturb entropy, drop tokens from the prompt/fact, and add
    small Gaussian chaos noise to continuous features so routing must generalize.
    """
    if shadow_n < 6:
        raise ValueError(f"shadow_n must be >= 6 per gate policy, got {shadow_n}")
    n = len(records)
    rng = ChaosRNG(seed=seed, lanes=64, decimate=3)
    crt = CRTPrimeAddress()
    folds: list[dict[str, Any]] = []

    for fold in range(shadow_n):
        perm = np.argsort(np.asarray(rng.uniform(n), dtype=np.float64), kind="stable")
        val_size = max(10, n // 5)
        val_idx = [int(i) for i in perm[:val_size]]
        val_set = set(val_idx)
        train_idx = [i for i in range(n) if i not in val_set]

        queries: list[dict[str, Any]] = []
        for idx in val_idx:
            rec = records[idx]
            words = f"{rec['space']} {rec['fact']} {rec['prompt']}".split()
            # Keep ~70% of words deterministically via ChaosRNG mask
            keep_mask = np.asarray(rng.uniform(len(words)), dtype=np.float64) >= 0.30
            kept = [w for w, keep in zip(words, keep_mask) if keep] or words[:3]
            eps = float(rng.normal()) * 0.08
            noisy_entropy = max(0.0, float(rec["entropy_bits"]) + eps)
            feat = extract_query_features(
                entropy_bits=noisy_entropy,
                dim=rec["dim"],
                direction=str(rec["direction"]),
                text=" ".join(kept),
                crt_address=int(rec["crt_address"]),
                state=str(rec.get("state", "alive")),
                crt=crt,
            )
            queries.append({
                "record_index": idx,
                "record_id": rec["record_id"],
                "true_lens": str(rec["lens"]),
                "feat": feat,
            })

        folds.append({
            "fold": fold,
            "train_indices": train_idx,
            "val_indices": val_idx,
            "queries": queries,
        })
    return folds
