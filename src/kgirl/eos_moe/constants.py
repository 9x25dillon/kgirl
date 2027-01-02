"""Canonical constants and evidence-level registry for SEQUENCE-MoE (eos_moe).

Evidence discipline:
  - L0: executed and observed in code
  - L1: published architecture / mathematical / physical constant
  - L2: rounded or configured estimate (assumptions explicitly recorded)
  - L3: illustrative construction (never measured logits or telemetry)
"""
from __future__ import annotations

import math
from typing import Any

# Public Qwen2.5-7B architecture / tokenizer values (L1)
HIDDEN: int = 3584
LAYERS: int = 28
VOCAB: int = 152064
IM_END: int = 151645
IM_START: int = 151644
ROPE_BASE: float = 1_000_000.0
ROTARY_PAIRS: int = 64
HEAD_DIM: int = 128
KV_HEADS: int = 4  # GQA (L1)

# Derived mathematical quantities (recomputed deterministically at runtime -> L0)
LOG2_VOCAB: float = math.log2(VOCAB)
COSINE_SD: float = 1.0 / math.sqrt(HIDDEN)
SHELL_FRACTION: float = 1.0 - (0.999 ** HIDDEN)
V5_UNIT_BALL: float = 8.0 * (math.pi ** 2) / 15.0  # peak unit-ball volume (n=5)
V6_UNIT_BALL: float = (math.pi ** 3) / 6.0

# Published math / physics constants (L1)
FEIGENBAUM_DELTA: float = 4.66920160910299
ATTRACTOR_DIM: float = 0.538
POLYA_3D_RETURN: float = 0.3405373295509991
MOON_LIGHT_SECONDS: float = 1.282
SUN_LIGHT_SECONDS: float = 499.0
SI_DEBYE_THZ: float = 13.44

# Rounded / configured runtime estimates (L2)
DEFAULT_KV_CTX_TOKENS: int = 24576  # 24 Ki tokens -> q8=0.65625 GiB, fp16=1.3125 GiB
OLLAMA_KEEPALIVE_DEFAULT_MIN: float = 5.0  # L1: Ollama default keep-alive
OLLAMA_KEEPALIVE_CONFIGURED_MIN: float = 10.0  # L2: configured value, not default

# CRT prime clocks (first 12 primes, coprime arithmetic mirror of RoPE)
PRIMES: tuple[int, ...] = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
CRT_MOD: int = math.prod(PRIMES)  # 7420738134810

# Feigenbaum exploration -> convergence annealing checkpoints
ANNEAL_CHECKPOINTS: tuple[float, ...] = (
    4.0,
    3.5699456,
    3.5644073,
    3.5440903,
    3.4494897,
    3.0,
    2.9,
)

# Published period-doubling bifurcation points r_1..r_9 of logistic map x -> r*x*(1-x) (L1)
FEIGENBAUM_BIFURCATION_POINTS: tuple[float, ...] = (
    3.0,
    3.449489742783178,
    3.5440903595519228,
    3.5644072660954326,
    3.5687594195438264,
    3.5696916098013926,
    3.5698912593781213,
    3.5699340183739765,
    3.569943176048403,
)

# Canonical cascade / mirror sentences
SOURCE_SENTENCE: str = "Nothing stops moving until everything stops agreeing."
MIRROR_SENTENCE: str = "Everything stands still until it starts moving together."


def kv_cache_gib(ctx_tokens: int = DEFAULT_KV_CTX_TOKENS, kv_quant: str = "q8") -> dict[str, Any]:
    """Compute KV cache size in GiB with explicit quantization assumption (L2)."""
    bytes_per_elem = {"q8": 1, "fp16": 2, "bf16": 2, "fp32": 4}.get(kv_quant)
    if bytes_per_elem is None:
        raise ValueError(f"unsupported kv_quant: {kv_quant!r}")
    total_bytes = 2 * LAYERS * KV_HEADS * HEAD_DIM * int(ctx_tokens) * bytes_per_elem
    return {
        "gib": total_bytes / float(1 << 30),
        "bytes": total_bytes,
        "ctx_tokens": int(ctx_tokens),
        "kv_quant": kv_quant,
        "evidence": "L2",
    }


def rope_period(pair_index: int, rotary_pairs: int = ROTARY_PAIRS, base: float = ROPE_BASE) -> float:
    """RoPE wavelength/period in tokens for rotary pair index i in [0, rotary_pairs)."""
    if not (0 <= pair_index < rotary_pairs):
        raise ValueError(f"pair_index {pair_index} out of range [0, {rotary_pairs})")
    theta = base ** (-pair_index / float(rotary_pairs))
    return (2.0 * math.pi) / theta


CANONICAL_CONSTANTS: dict[str, dict[str, Any]] = {
    "hidden": {"value": HIDDEN, "evidence": "L1"},
    "layers": {"value": LAYERS, "evidence": "L1"},
    "vocab": {"value": VOCAB, "evidence": "L1"},
    "im_end": {"value": IM_END, "evidence": "L1"},
    "im_start": {"value": IM_START, "evidence": "L1"},
    "rope_base": {"value": ROPE_BASE, "evidence": "L1"},
    "rotary_pairs": {"value": ROTARY_PAIRS, "evidence": "L1"},
    "head_dim": {"value": HEAD_DIM, "evidence": "L1"},
    "kv_heads": {"value": KV_HEADS, "evidence": "L1"},
    "log2_vocab": {"value": LOG2_VOCAB, "evidence": "L0"},
    "cosine_sd": {"value": COSINE_SD, "evidence": "L0"},
    "shell_fraction": {"value": SHELL_FRACTION, "evidence": "L0"},
    "v5_unit_ball": {"value": V5_UNIT_BALL, "evidence": "L0"},
    "v6_unit_ball": {"value": V6_UNIT_BALL, "evidence": "L0"},
    "rope_period_i0": {"value": rope_period(0), "evidence": "L0"},
    "rope_period_i63": {"value": rope_period(ROTARY_PAIRS - 1), "evidence": "L0"},
    "feigenbaum_delta": {"value": FEIGENBAUM_DELTA, "evidence": "L1"},
    "attractor_dim": {"value": ATTRACTOR_DIM, "evidence": "L1"},
    "polya_3d_return": {"value": POLYA_3D_RETURN, "evidence": "L1"},
    "kv_cache_q8_gib": {"value": kv_cache_gib(kv_quant="q8")["gib"], "evidence": "L2"},
    "kv_cache_fp16_gib": {"value": kv_cache_gib(kv_quant="fp16")["gib"], "evidence": "L2"},
    "ollama_keepalive_default_min": {"value": OLLAMA_KEEPALIVE_DEFAULT_MIN, "evidence": "L1"},
    "ollama_keepalive_configured_min": {"value": OLLAMA_KEEPALIVE_CONFIGURED_MIN, "evidence": "L2"},
    "crt_mod": {"value": CRT_MOD, "evidence": "L0"},
}


def verify_canonical_constants() -> dict[str, Any]:
    """Recompute and assert all canonical identities (L0)."""
    assert CRT_MOD == 7420738134810
    assert abs(LOG2_VOCAB - 17.214326) < 1e-4
    assert abs(COSINE_SD - 0.0167038) < 1e-6
    assert abs(SHELL_FRACTION - 0.972295) < 1e-4
    assert V5_UNIT_BALL > V6_UNIT_BALL
    assert abs(V5_UNIT_BALL - 5.263789) < 1e-4
    assert abs(V6_UNIT_BALL - 5.167713) < 1e-4
    t0 = rope_period(0)
    t63 = rope_period(ROTARY_PAIRS - 1)
    assert abs(t0 - 6.283185) < 1e-4
    assert abs(t63 - 5.063e6) / 5.063e6 < 1e-3
    q8 = kv_cache_gib(kv_quant="q8")["gib"]
    fp16 = kv_cache_gib(kv_quant="fp16")["gib"]
    assert abs(q8 - 0.65625) < 1e-9
    assert abs(fp16 - 1.3125) < 1e-9
    return {
        "verified": True,
        "evidence": "L0",
        "log2_vocab": round(LOG2_VOCAB, 6),
        "cosine_sd": round(COSINE_SD, 6),
        "shell_fraction": round(SHELL_FRACTION, 6),
        "v5": round(V5_UNIT_BALL, 6),
        "v6": round(V6_UNIT_BALL, 6),
        "rope_t0": round(t0, 6),
        "rope_t63": round(t63, 2),
        "kv_q8_gib": q8,
        "kv_fp16_gib": fp16,
        "crt_mod": CRT_MOD,
    }
