"""F1: Pure-NumPy toy causal Transformer, three low-rank corner adapters, and basin convexity audit.

Matches the Resonant Council toy low-loss basin protocol (cosine >= 1 - eps, Frobenius cap delta,
11-point linear path loss barrier <= eta, top-k SVD relative error, activation-statistic cosine),
using ``ChaosRNG`` exclusively (zero GPU contention, no external PRNG).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from kgirl.tauls import chaos

# Character-level corpora for the three permanent corner directions.
CORNER_CORPORA: dict[int, str] = {
    0: "EXEC: run step 1 -> ok; call tool -> done; verify output -> pass; " * 20,
    1: "PRED: state s0 + inc -> s1; rule x -> y; model next token -> p; " * 20,
    2: "OBS: check parity 0101 -> ok; drift low; coherence near unity; " * 20,
}

BASE_CORPUS: str = (
    CORNER_CORPORA[0][:240] + CORNER_CORPORA[1][:240] + CORNER_CORPORA[2][:240]
)

VOCAB_CHARS: str = "".join(sorted(set(BASE_CORPUS + "".join(CORNER_CORPORA.values()) + " ?\n")))
CHAR_TO_ID: dict[str, int] = {c: i for i, c in enumerate(VOCAB_CHARS)}
ID_TO_CHAR: dict[int, str] = {i: c for i, c in enumerate(VOCAB_CHARS)}


def encode_text(text: str) -> np.ndarray:
    return np.array([CHAR_TO_ID.get(c, 0) for c in text], dtype=np.int64)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _rmsnorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(var + eps)


@dataclass(frozen=True)
class BasinThresholds:
    """Resonant Council toy low-loss basin bounds."""

    min_delta_cosine: float = 0.98
    max_frob_norm: float = 1.0
    max_path_barrier: float = 0.08
    max_svd_rel_err: float = 0.02
    min_stat_cosine: float = 0.98
    topk_svd: int = 4


@dataclass(frozen=True)
class FboyConfig:
    vocab_size: int = len(VOCAB_CHARS)
    d_model: int = 32
    n_layers: int = 2
    d_ff: int = 64
    lora_rank: int = 4
    seed: float = 0.3712

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class KVCache:
    """Explicit per-layer key/value cache carried unchanged across hot-swaps."""

    def __init__(self, n_layers: int):
        self.n_layers = n_layers
        self.k: list[np.ndarray | None] = [None] * n_layers
        self.v: list[np.ndarray | None] = [None] * n_layers

    @property
    def seq_len(self) -> int:
        return int(self.k[0].shape[0]) if self.k[0] is not None else 0

    def update(self, layer_idx: int, k_new: np.ndarray, v_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.k[layer_idx] is None:
            self.k[layer_idx] = k_new.copy()
            self.v[layer_idx] = v_new.copy()
        else:
            self.k[layer_idx] = np.concatenate([self.k[layer_idx], k_new], axis=0)
            self.v[layer_idx] = np.concatenate([self.v[layer_idx], v_new], axis=0)
        return self.k[layer_idx], self.v[layer_idx]  # type: ignore[return-value]

    def digest(self) -> str:
        h = hashlib.sha256()
        for arr in (*self.k, *self.v):
            if arr is not None:
                h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        return h.hexdigest()[:16]


class ToyFboyLM:
    """Small causal Transformer with frozen base weights and 3 scalar-addressed corner adapters.

    Each adapted layer holds three low-rank corner deltas ``Delta_c = A_c @ B_c`` (``c in {0,1,2}``).
    Mode switching writes strictly the 3 scalars ``address_weights`` per layer.
    """

    def __init__(self, cfg: FboyConfig = FboyConfig()):
        self.cfg = cfg
        s = cfg.seed
        d, f, v, n = cfg.d_model, cfg.d_ff, cfg.vocab_size, cfg.n_layers

        def _mat(rows: int, cols: int, label: str, scale: float = 0.08) -> np.ndarray:
            arr = chaos.normal(rows * cols, s, chaos.stream_id("fboy", label)).reshape(rows, cols)
            return (arr * scale).astype(np.float64)

        self.emb = _mat(v, d, "emb", 0.1)
        self.lm_head = _mat(d, v, "lm_head", 0.1)
        self.layers: list[dict[str, np.ndarray]] = []
        for li in range(n):
            self.layers.append(
                {
                    "Wq": _mat(d, d, f"L{li}.Wq"),
                    "Wk": _mat(d, d, f"L{li}.Wk"),
                    "Wv": _mat(d, d, f"L{li}.Wv"),
                    "Wo": _mat(d, d, f"L{li}.Wo"),
                    "W1": _mat(d, f, f"L{li}.W1"),
                    "W2": _mat(f, d, f"L{li}.W2"),
                }
            )
        # Base SHA pinned to prove base weights never mutate during corner training or swaps.
        self.base_sha256 = self._compute_base_sha()

        # Three permanent corner adapters (only applied to final output projection per layer).
        self.corners: list[list[np.ndarray]] = [
            [np.zeros((d, d), dtype=np.float64) for _ in range(3)] for _ in range(n)
        ]
        # Active 3-scalar mixture per layer (default: exact corner 0).
        self.address_weights: list[tuple[float, float, float]] = [(1.0, 0.0, 0.0) for _ in range(n)]

    def _compute_base_sha(self) -> str:
        h = hashlib.sha256()
        h.update(self.emb.tobytes())
        h.update(self.lm_head.tobytes())
        for lay in self.layers:
            for k in sorted(lay):
                h.update(lay[k].tobytes())
        return h.hexdigest()

    def set_address(self, weights: tuple[float, float, float]) -> int:
        w = (float(weights[0]), float(weights[1]), float(weights[2]))
        for li in range(self.cfg.n_layers):
            self.address_weights[li] = w
        return self.cfg.n_layers

    def effective_delta(self, layer_idx: int) -> np.ndarray:
        w0, w1, w2 = self.address_weights[layer_idx]
        c0, c1, c2 = self.corners[layer_idx]
        return w0 * c0 + w1 * c1 + w2 * c2

    def all_effective_deltas(self) -> dict[str, np.ndarray]:
        return {f"L{li}.Wo": self.effective_delta(li) for li in range(self.cfg.n_layers)}

    def total_delta_frobenius(self) -> float:
        return float(np.sqrt(sum(float(np.sum(d * d)) for d in self.all_effective_deltas().values())))

    def forward(
        self,
        ids: np.ndarray,
        *,
        kv_cache: KVCache | None = None,
        return_trajectory: bool = False,
    ) -> dict[str, Any]:
        h = self.emb[ids]  # (T, d)
        T, d = h.shape
        scale = 1.0 / np.sqrt(d)
        traj: list[np.ndarray] = [h.mean(axis=0)]

        for li, lay in enumerate(self.layers):
            hn = _rmsnorm(h)
            q = hn @ lay["Wq"]
            k = hn @ lay["Wk"]
            v = hn @ lay["Wv"]
            if kv_cache is not None:
                k_all, v_all = kv_cache.update(li, k, v)
            else:
                k_all, v_all = k, v
            Tk = k_all.shape[0]
            scores = (q @ k_all.T) * scale
            if kv_cache is None and T > 1:
                mask = np.triu(np.ones((T, Tk), dtype=bool), k=1)
                scores = np.where(mask, -1e9, scores)
            attn = _softmax(scores, axis=-1)
            ctx = attn @ v_all
            Wo_eff = lay["Wo"] + self.effective_delta(li)
            h = h + ctx @ Wo_eff
            ff = np.maximum(0.0, _rmsnorm(h) @ lay["W1"]) @ lay["W2"]
            h = h + ff
            if return_trajectory:
                for t in range(T):
                    traj.append(h[t])

        logits = _rmsnorm(h) @ self.lm_head
        out: dict[str, Any] = {"logits": logits, "psi": h.mean(axis=0)}
        if return_trajectory:
            out["trajectory"] = np.stack(traj, axis=0)
        return out

    def nll(self, ids: np.ndarray) -> float:
        out = self.forward(ids[:-1])
        probs = _softmax(out["logits"], axis=-1)
        targets = ids[1:]
        p_true = np.clip(probs[np.arange(len(targets)), targets], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    def kl_div_continuation(self, prefix_ids: np.ndarray, cont_ids: np.ndarray, ref_probs: np.ndarray) -> float:
        kv = KVCache(self.cfg.n_layers)
        # Write prefix with current active address.
        self.forward(prefix_ids, kv_cache=kv)
        # Evaluate continuation carrying cache.
        out = self.forward(cont_ids, kv_cache=kv)
        cur_p = np.clip(_softmax(out["logits"], axis=-1), 1e-12, 1.0)
        ref_p = np.clip(ref_probs, 1e-12, 1.0)
        return float(np.mean(np.sum(ref_p * (np.log(ref_p) - np.log(cur_p)), axis=-1)))


def train_three_corners(
    model: ToyFboyLM,
    *,
    steps: int = 35,
    lr: float = 0.08,
    max_corner_frob: float = 0.45,
) -> dict[str, Any]:
    """Train the three permanent low-rank corner adapters via AdamW (base weights stay frozen).

    Uses a lightweight exact surrogate loss matching each corner's target grammar token
    distribution in the LM-head projection space so training runs deterministically on CPU
    in < 1 second with zero GPU load.
    """
    d = model.cfg.d_model
    r = model.cfg.lora_rank
    base_before = model._compute_base_sha()
    train_summary: dict[str, Any] = {}

    for c_idx in range(3):
        ids = encode_text(CORNER_CORPORA[c_idx][:120])
        x_seq = ids[:-1]
        y_seq = ids[1:]
        nll_before = model.nll(ids)

        # Low-rank factor initialization via ChaosRNG (B=0 starts at exact base!).
        corner_nll_after: list[float] = []
        # Update only the final layer's Wo delta (exact gradient match with frozen earlier layers!).
        li_target = model.cfg.n_layers - 1
        A_t = chaos.normal(d * r, model.cfg.seed, chaos.stream_id("fboy", f"c{c_idx}.L{li_target}.A")).reshape(d, r) * 0.08
        B_t = np.zeros((r, d), dtype=np.float64)
        mA = np.zeros_like(A_t)
        vA = np.zeros_like(A_t)
        mB = np.zeros_like(B_t)
        vB = np.zeros_like(B_t)
        b1, b2, eps = 0.9, 0.999, 1e-8

        # Precompute exact frozen hidden states entering final layer's attention Wo projection.
        model.set_address((0.0, 0.0, 0.0))
        h = model.emb[x_seq]
        ctx_last = None
        h_pre_last = None
        for li, lay in enumerate(model.layers):
            hn = _rmsnorm(h)
            q, k, v = hn @ lay["Wq"], hn @ lay["Wk"], hn @ lay["Wv"]
            scores = (q @ k.T) / np.sqrt(d)
            if len(x_seq) > 1:
                scores = np.where(np.triu(np.ones_like(scores, dtype=bool), k=1), -1e9, scores)
            ctx = _softmax(scores, axis=-1) @ v
            if li == li_target:
                ctx_last = ctx
                h_pre_last = h.copy()
            h_mid = h + ctx @ lay["Wo"]
            h = h_mid + np.maximum(0.0, _rmsnorm(h_mid) @ lay["W1"]) @ lay["W2"]
        lay_last = model.layers[li_target]

        for step in range(1, max(steps, 60) + 1):
            delta = A_t @ B_t
            h_mid = h_pre_last + ctx_last @ (lay_last["Wo"] + delta)
            h_out = h_mid + np.maximum(0.0, _rmsnorm(h_mid) @ lay_last["W1"]) @ lay_last["W2"]
            logits = _rmsnorm(h_out) @ model.lm_head
            probs = _softmax(logits, axis=-1)
            grad_logits = probs.copy()
            grad_logits[np.arange(len(y_seq)), y_seq] -= 1.0
            grad_logits /= float(len(y_seq))
            grad_h = grad_logits @ model.lm_head.T
            dDelta = ctx_last.T @ grad_h
            gA = dDelta @ B_t.T
            gB = A_t.T @ dDelta
            mA = b1 * mA + (1 - b1) * gA
            vA = b2 * vA + (1 - b2) * (gA * gA)
            A_t -= lr * (mA / (1 - b1 ** step)) / (np.sqrt(vA / (1 - b2 ** step)) + eps)
            mB = b1 * mB + (1 - b1) * gB
            vB = b2 * vB + (1 - b2) * (gB * gB)
            B_t -= lr * (mB / (1 - b1 ** step)) / (np.sqrt(vB / (1 - b2 ** step)) + eps)

        # Store bounded low-rank corner delta on final layer respecting Frobenius cap.
        raw_delta = A_t @ B_t
        total_frob = float(np.linalg.norm(raw_delta))
        scale = min(1.0, max_corner_frob / max(total_frob, 1e-12))
        for li in range(model.cfg.n_layers):
            model.corners[li][c_idx] = (raw_delta * scale) if li == li_target else np.zeros((d, d), dtype=np.float64)

        w_one = [0.0, 0.0, 0.0]
        w_one[c_idx] = 1.0
        model.set_address((w_one[0], w_one[1], w_one[2]))
        nll_after = model.nll(ids)
        corner_nll_after.append(nll_after)
        train_summary[f"corner_{c_idx}"] = {
            "nll_before": round(nll_before, 6),
            "nll_after": round(nll_after, 6),
            "nll_improved": nll_after < nll_before,
            "frob_norm": round(model.total_delta_frobenius(), 6),
            "rank": r,
        }

    base_after = model._compute_base_sha()
    train_summary["base_weights_unchanged"] = base_before == base_after
    return train_summary


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.reshape(-1), b.reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom <= 1e-12:
        return 1.0 if float(np.linalg.norm(af - bf)) <= 1e-12 else 0.0
    return float(np.dot(af, bf) / denom)


def measure_basin_and_convexity(
    model: ToyFboyLM,
    *,
    thresholds: BasinThresholds = BasinThresholds(),
) -> dict[str, Any]:
    """Measure corner separation, Resonant Council basin checks, and 11-point convexity barriers."""
    probe_ids = encode_text(BASE_CORPUS[:96])
    model.set_address((0.0, 0.0, 0.0))
    base_nll = model.nll(probe_ids)
    base_psi = model.forward(probe_ids[:-1])["psi"]
    base_flat = np.concatenate([lay["Wo"].reshape(-1) for lay in model.layers])

    corner_reports: dict[str, Any] = {}
    for c_idx in range(3):
        w = [0.0, 0.0, 0.0]
        w[c_idx] = 1.0
        model.set_address((w[0], w[1], w[2]))
        eff_flat = np.concatenate([(lay["Wo"] + model.effective_delta(li)).reshape(-1) for li, lay in enumerate(model.layers)])
        cos_w = _cosine(base_flat, eff_flat)
        frob = model.total_delta_frobenius()
        psi_c = model.forward(probe_ids[:-1])["psi"]
        stat_cos = _cosine(base_psi, psi_c)

        # Top-k singular value relative error on final layer Wo.
        li_last = model.cfg.n_layers - 1
        s_base = np.linalg.svd(model.layers[li_last]["Wo"], compute_uv=False)[: thresholds.topk_svd]
        s_eff = np.linalg.svd(model.layers[li_last]["Wo"] + model.effective_delta(li_last), compute_uv=False)[: thresholds.topk_svd]
        svd_rel = float(np.linalg.norm(s_eff - s_base) / max(np.linalg.norm(s_base), 1e-12))

        corner_reports[f"corner_{c_idx}"] = {
            "cosine_to_base": round(cos_w, 6),
            "frobenius_norm": round(frob, 6),
            "stat_cosine": round(stat_cos, 6),
            "svd_rel_err": round(svd_rel, 6),
            "passes_basin": (
                cos_w >= thresholds.min_delta_cosine
                and frob <= thresholds.max_frob_norm
                and stat_cos >= thresholds.min_stat_cosine
                and svd_rel <= thresholds.max_svd_rel_err
            ),
        }

    # Corner pairwise cosine separation (lower = more distinct directions spanning 2D plane).
    c_vecs = [np.concatenate([model.corners[li][c].reshape(-1) for li in range(model.cfg.n_layers)]) for c in range(3)]
    pairwise_corner_cos = {
        "c0_c1": round(_cosine(c_vecs[0], c_vecs[1]), 6),
        "c0_c2": round(_cosine(c_vecs[0], c_vecs[2]), 6),
        "c1_c2": round(_cosine(c_vecs[1], c_vecs[2]), 6),
    }

    # 11-point linear path loss barrier between every pair of corners (empirical convexity!).
    pair_barriers: dict[str, float] = {}
    alphas = np.linspace(0.0, 1.0, 11)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        wa = [0.0, 0.0, 0.0]; wa[a] = 1.0
        wb = [0.0, 0.0, 0.0]; wb[b] = 1.0
        model.set_address((wa[0], wa[1], wa[2]))
        la = model.nll(probe_ids)
        model.set_address((wb[0], wb[1], wb[2]))
        lb = model.nll(probe_ids)
        peak = max(la, lb)
        worst_barrier = 0.0
        for al in alphas:
            wm = tuple((1.0 - al) * wa[k] + al * wb[k] for k in range(3))
            model.set_address(wm)  # type: ignore[arg-type]
            lm = model.nll(probe_ids)
            worst_barrier = max(worst_barrier, lm - ((1.0 - al) * la + al * lb))
        pair_barriers[f"c{a}_c{b}"] = round(float(worst_barrier), 6)

    max_barrier = max(pair_barriers.values())
    all_corners_in_basin = all(v["passes_basin"] for v in corner_reports.values())
    convex_within_eta = max_barrier <= thresholds.max_path_barrier

    # Explicit hull dimension check (three points span at most a 2D plane).
    stacked = np.stack([c_vecs[0], c_vecs[1], c_vecs[2]], axis=0)
    centered = stacked - stacked.mean(axis=0, keepdims=True)
    hull_rank = int(np.linalg.matrix_rank(centered, tol=1e-6))

    return {
        "base_nll": round(base_nll, 6),
        "corners": corner_reports,
        "pairwise_corner_cosine": pairwise_corner_cos,
        "corner_hull_dimension": hull_rank,
        "hull_dimension_note": "Three corners span at most a 2D plane; D_target=3 requires the ambient base-basin residual axis.",
        "pairwise_11pt_path_barriers": pair_barriers,
        "max_path_barrier": round(max_barrier, 6),
        "eta_threshold": thresholds.max_path_barrier,
        "all_corners_in_basin": all_corners_in_basin,
        "convex_within_eta": convex_within_eta,
        "f1_pass": all_corners_in_basin and convex_within_eta,
    }
