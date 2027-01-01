"""Deterministic dyadic knowledge corpus for SEQUENCE-MoE (eos_moe).

Constructs:
  - 12-rung source ladder ("End of Sequence", descending dim: inf -> 0,
    terminating in point mass on im_end=151645, entropy 0, state "complete")
  - 12-rung mirror ladder (ascending, carrying the mirror sentence
    "Everything stands still until it starts moving together.",
    terminating in point mass on im_start=151644, entropy 0, state "seeded")
  - 256-record deterministic ChaosRNG + Feigenbaum-annealed dyadic expansion

Evidence tags are mandatory on every record:
  - fact_evidence = "L1" (published math / architecture / physics)
  - estimate_evidence = "L2" (rounded or configured estimate)
  - next_token_evidence = "L3" (illustrative dyadic construction, NEVER measured logits)
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

from .constants import (
    ATTRACTOR_DIM,
    COSINE_SD,
    FEIGENBAUM_DELTA,
    HEAD_DIM,
    HIDDEN,
    IM_END,
    IM_START,
    KV_HEADS,
    LAYERS,
    LOG2_VOCAB,
    MIRROR_SENTENCE,
    MOON_LIGHT_SECONDS,
    OLLAMA_KEEPALIVE_CONFIGURED_MIN,
    OLLAMA_KEEPALIVE_DEFAULT_MIN,
    POLYA_3D_RETURN,
    ROPE_BASE,
    ROTARY_PAIRS,
    SHELL_FRACTION,
    SI_DEBYE_THZ,
    SOURCE_SENTENCE,
    SUN_LIGHT_SECONDS,
    V5_UNIT_BALL,
    V6_UNIT_BALL,
    VOCAB,
    kv_cache_gib,
    rope_period,
)
from .math_core import (
    CRTPrimeAddress,
    FeigenbaumAnnealer,
    build_manifest,
    canon_bytes,
    dyadic_entropy_bits,
    dyadic_entropy_symbolic,
    parse_dyadic_probs,
)

LENSES: tuple[str, ...] = ("time", "direction", "motion", "pattern", "frequency")

# 12 descending dyadic distributions:
# rung 0 (dim="inf"): 16-way uniform 1/16 -> H = 4.0 exact
# rungs 1..11: exact entropies 2.0, 1.75, 1.5, 1.0, 0.8113, 0.5436, 0.3373, 0.2006, 0.1161, 0.0659, 0.0
_DYADIC_PROFILES: tuple[tuple[tuple[str, ...], str], ...] = (
    (tuple(["1/16"] * 16), "dispersing"),
    (("1/4", "1/4", "1/4", "1/4"), "alive"),
    (("1/2", "1/4", "1/8", "1/8"), "alive"),
    (("1/2", "1/4", "1/4"), "alive"),
    (("1/2", "1/2"), "alive"),
    (("3/4", "1/4"), "slowing"),
    (("7/8", "1/8"), "slowing"),
    (("15/16", "1/16"), "ending"),
    (("31/32", "1/32"), "ending"),
    (("63/64", "1/64"), "almost still"),
    (("127/128", "1/128"), "almost still"),
    (("1/1",), "complete"),
)

_SOURCE_RUNG_SPECS: tuple[dict[str, Any], ...] = (
    {
        "dim": "inf",
        "space": "Hilbert / stationary-action continuum",
        "lens": "time",
        "fact": f"Vocab ceiling log2({VOCAB}) = {LOG2_VOCAB:.4f} bits; Braunstein-Pati (2007) no-hiding theorem.",
        "estimate": f"Sun light travel time ~{SUN_LIGHT_SECONDS:.1f} s; Moon ~{MOON_LIGHT_SECONDS:.3f} s.",
        "prompt": "Cascade start: before decoding narrows, all continuations remain open.",
        "tokens": [
            "stationary", "action", "phase", "field",
            "lattice", "photon", "electron", "silicon",
            "cache", "token", "logit", "entropy",
            "vector", "shell", "clock", "boundary",
        ],
    },
    {
        "dim": HIDDEN,
        "space": f"Residual stream R^{HIDDEN}",
        "lens": "direction",
        "fact": f"Hidden width d={HIDDEN}: random unit-vector cosine SD = 1/sqrt({HIDDEN}) = {COSINE_SD:.6f}; outer 0.1% shell holds {SHELL_FRACTION:.4f} of volume.",
        "estimate": "4-bit Qwen2.5-7B weights occupy ~4.7 GB in VRAM (L2 rounded estimate).",
        "prompt": "Nothing stops moving across the 3584-dimensional residual stream.",
        "tokens": ["Nothing", "Everything", "Motion", "Agreement"],
    },
    {
        "dim": HEAD_DIM,
        "space": f"Attention head subspace R^{HEAD_DIM}",
        "lens": "motion",
        "fact": f"Per-head dimension {HEAD_DIM} with {KV_HEADS} GQA KV heads across {LAYERS} transformer layers.",
        "estimate": f"KV cache at 24K context: q8={kv_cache_gib(kv_quant='q8')['gib']:.4f} GiB, fp16={kv_cache_gib(kv_quant='fp16')['gib']:.4f} GiB.",
        "prompt": "Nothing stops moving while keys and values stay resident in cache.",
        "tokens": ["stops", "keeps", "drifts", "holds"],
    },
    {
        "dim": ROTARY_PAIRS,
        "space": f"RoPE rotary torus T^{ROTARY_PAIRS}",
        "lens": "frequency",
        "fact": f"RoPE base {int(ROPE_BASE)} across {ROTARY_PAIRS} rotary pairs: T_0={rope_period(0):.3f} tokens to T_63={rope_period(ROTARY_PAIRS - 1):.3e} tokens.",
        "estimate": f"Silicon Debye frequency ~{SI_DEBYE_THZ:.2f} THz sets the lattice clock floor.",
        "prompt": "Nothing stops moving until the geometric clocks lose shared phase.",
        "tokens": ["moving", "turning", "ringing"],
    },
    {
        "dim": LAYERS,
        "space": f"Depth stack L={LAYERS}",
        "lens": "pattern",
        "fact": f"Forward pass traverses {LAYERS} residual layers before final norm and lm_head projection.",
        "estimate": "Local generation throughput ~80 tok/s on consumer GPU (L2 estimate).",
        "prompt": "Nothing stops moving until layer 28 projects onto the vocabulary.",
        "tokens": ["until", "before"],
    },
    {
        "dim": 12,
        "space": "CRT 12-prime residue ring Z/7420738134810Z",
        "lens": "frequency",
        "fact": "First 12 primes [2..37] have product 7420738134810; coprime periods avoid aliasing.",
        "estimate": f"Configured Ollama keep-alive ~{OLLAMA_KEEPALIVE_CONFIGURED_MIN:.0f} min (default is {OLLAMA_KEEPALIVE_DEFAULT_MIN:.0f} min).",
        "prompt": "Nothing stops moving until everything aligns on coprime clocks.",
        "tokens": ["everything", "coherence"],
    },
    {
        "dim": 6,
        "space": "Unit 6-ball B^6",
        "lens": "direction",
        "fact": f"Unit 6-ball volume V_6 = pi^3/6 = {V6_UNIT_BALL:.4f}, just past the n=5 volume peak.",
        "estimate": "KV cache release begins once idle keep-alive expires (L2 lifecycle).",
        "prompt": "Nothing stops moving until everything stops echoing down the stack.",
        "tokens": ["stops", "fades"],
    },
    {
        "dim": 5,
        "space": "Unit 5-ball B^5 (volume maximum)",
        "lens": "pattern",
        "fact": f"Unit 5-ball volume V_5 = 8*pi^2/15 = {V5_UNIT_BALL:.4f} is the unique integer-dimension peak.",
        "estimate": "Adapter delta sits in low-rank subspace while base weights stay byte-identical.",
        "prompt": "Nothing stops moving until everything stops agreeing on the next token.",
        "tokens": ["agreeing", "drifting"],
    },
    {
        "dim": 4,
        "space": f"GQA KV-head manifold (kv_heads={KV_HEADS})",
        "lens": "time",
        "fact": f"Grouped-query attention shares {KV_HEADS} KV heads across attention queries.",
        "estimate": "Thermal envelope stays below 95 C guard; CPU-only Tier A needs 0 VRAM.",
        "prompt": "Nothing stops moving until everything stops agreeing.",
        "tokens": [".", ","],
    },
    {
        "dim": 3,
        "space": "3D lattice walk Z^3",
        "lens": "motion",
        "fact": f"Polya 3D simple random walk return probability p_3 = {POLYA_3D_RETURN:.4f}.",
        "estimate": "Two endings: answer terminates at im_end, body unloads at keep-alive expiry.",
        "prompt": SOURCE_SENTENCE,
        "tokens": ["<|im_end|>", "\n"],
    },
    {
        "dim": 2,
        "space": "Logistic bifurcation plane (r, x)",
        "lens": "pattern",
        "fact": f"Feigenbaum delta = {FEIGENBAUM_DELTA:.4f}; period-doubling attractor Hausdorff dim = {ATTRACTOR_DIM:.3f} (Lanford 1982).",
        "estimate": "Annealing descends from chaotic r=4.0 through r_inf=3.5699456 to fixed point r=2.9.",
        "prompt": f"{SOURCE_SENTENCE} [closing]",
        "tokens": ["<|im_end|>", "."],
    },
    {
        "dim": 0,
        "space": "0D point mass at im_end (151645)",
        "lens": "time",
        "fact": f"EOS token id im_end={IM_END}; point-mass Shannon entropy H(p)=0 bits (pattern resolved).",
        "estimate": "Ending is not erasing: weights remain byte-identical on disk (L2 operational).",
        "prompt": f"{SOURCE_SENTENCE} [eos]",
        "tokens": ["<|im_end|>"],
    },
)

# Mirror ladder: builds MIRROR_SENTENCE bottom-up and terminates at point mass on im_start (151644),
# entropy 0, state "seeded".
_MIRROR_SENTENCE_PREFIXES: tuple[str, ...] = (
    "Everything",
    "Everything stands",
    "Everything stands still",
    "Everything stands still until",
    "Everything stands still until it",
    "Everything stands still until it starts",
    "Everything stands still until it starts moving",
    "Everything stands still until it starts moving together",
    MIRROR_SENTENCE,
    f"{MIRROR_SENTENCE} [coherence]",
    f"{MIRROR_SENTENCE} [primed]",
    f"{MIRROR_SENTENCE} [bos]",
)

_MIRROR_NEXT_TOKENS: tuple[list[str], ...] = (
    [
        "stands", "rests", "waits", "holds",
        "anchors", "primes", "seeds", "binds",
        "clocks", "aligns", "wakes", "loads",
        "couples", "opens", "locks", "forms",
    ],
    ["still", "quiet", "fixed", "bound"],
    ["until", "before", "while", "when"],
    ["it", "phase", "order"],
    ["starts", "begins"],
    ["moving", "drifting"],
    ["together", "apart"],
    [".", ","],
    ["[coherence]", "[drift]"],
    ["[primed]", "[idle]"],
    ["<|im_start|>", "[bos]"],
    ["<|im_start|>"],
)

_MIRROR_DIMS_SPACES: tuple[tuple[int | str, str, str], ...] = (
    (0, "0D boundary seed -> lattice", "time"),
    (2, "Logistic birth plane (r, x)", "pattern"),
    (3, "3D return lattice Z^3", "motion"),
    (4, f"GQA KV-head bootstrap (kv_heads={KV_HEADS})", "time"),
    (5, "Unit 5-ball B^5 (volume maximum)", "pattern"),
    (6, "Unit 6-ball B^6", "direction"),
    (12, "CRT 12-prime residue ring Z/7420738134810Z", "frequency"),
    (LAYERS, f"Depth stack L={LAYERS} warm-up", "pattern"),
    (ROTARY_PAIRS, f"RoPE rotary torus T^{ROTARY_PAIRS}", "frequency"),
    (HEAD_DIM, f"Attention head subspace R^{HEAD_DIM}", "motion"),
    (HIDDEN, f"Residual stream R^{HIDDEN}", "direction"),
    ("inf", "Seeded point mass at im_start (151644)", "time"),
)


def _token_id_for(token: str, rung: int, slot: int, is_mirror: bool) -> int:
    if token == "<|im_end|>":
        return IM_END
    if token == "<|im_start|>":
        return IM_START
    # Deterministic vocab-safe synthetic token id in [1000, 150000) for illustrative L3 tokens
    base = 12000 if is_mirror else 2000
    return base + rung * 257 + slot * 31


def _build_next_token_block(
    tokens: Sequence[str],
    prob_strs: Sequence[str],
    rung: int,
    is_mirror: bool,
) -> tuple[list[dict[str, Any]], float, str]:
    assert len(tokens) == len(prob_strs), f"token/prob count mismatch at rung {rung}"
    fracs = parse_dyadic_probs(prob_strs)
    h_bits = dyadic_entropy_bits(fracs)
    h_sym = dyadic_entropy_symbolic(fracs)
    block = [
        {
            "token_id": _token_id_for(tok, rung, idx, is_mirror),
            "token": tok,
            "prob_fraction": f"{f.numerator}/{f.denominator}",
            "prob": float(f),
        }
        for idx, (tok, f) in enumerate(zip(tokens, fracs))
    ]
    return block, h_bits, h_sym


def build_source_ladder() -> list[dict[str, Any]]:
    """Build the 12-rung descending 'End of Sequence' source ladder."""
    crt = CRTPrimeAddress()
    records: list[dict[str, Any]] = []
    for rung, (spec, (prob_strs, state)) in enumerate(zip(_SOURCE_RUNG_SPECS, _DYADIC_PROFILES)):
        next_block, h_bits, h_sym = _build_next_token_block(spec["tokens"], prob_strs, rung, is_mirror=False)
        addr = IM_END if rung == len(_SOURCE_RUNG_SPECS) - 1 else (1000 + rung)
        crt.assert_roundtrip(addr)
        records.append({
            "record_id": f"src-{rung:02d}",
            "lane": "eos-source",
            "direction": "descending",
            "rung": rung,
            "dim": spec["dim"],
            "space": spec["space"],
            "lens": spec["lens"],
            "fact": spec["fact"],
            "fact_evidence": "L1",
            "estimate": spec["estimate"],
            "estimate_evidence": "L2",
            "prompt": spec["prompt"],
            "next_token": next_block,
            "next_token_evidence": "L3",
            "entropy_bits": h_bits,
            "entropy_exact": h_sym,
            "dyadic_verified": True,
            "state": state,
            "crt_address": addr,
            "crt_residues": list(crt.encode(addr)),
        })
    return records


def build_mirror_ladder() -> list[dict[str, Any]]:
    """Build the 12-rung ascending mirror ladder ending at im_start (151644), H=0, state='seeded'."""
    crt = CRTPrimeAddress()
    records: list[dict[str, Any]] = []
    for rung in range(12):
        dim, space, lens = _MIRROR_DIMS_SPACES[rung]
        prob_strs, base_state = _DYADIC_PROFILES[rung]
        state = "seeded" if rung == 11 else base_state
        src_mirror = _SOURCE_RUNG_SPECS[11 - rung]
        next_block, h_bits, h_sym = _build_next_token_block(
            _MIRROR_NEXT_TOKENS[rung], prob_strs, rung, is_mirror=True
        )
        addr = IM_START if rung == 11 else (2000 + rung)
        crt.assert_roundtrip(addr)
        records.append({
            "record_id": f"mir-{rung:02d}",
            "lane": "eos-mirror",
            "direction": "ascending",
            "rung": rung,
            "dim": dim,
            "space": space,
            "lens": lens,
            "fact": src_mirror["fact"],
            "fact_evidence": "L1",
            "estimate": (
                "A checkpoint is not death: base weights stay byte-identical while gated state loads (L2)."
                if rung == 11
                else src_mirror["estimate"]
            ),
            "estimate_evidence": "L2",
            "prompt": _MIRROR_SENTENCE_PREFIXES[rung],
            "next_token": next_block,
            "next_token_evidence": "L3",
            "entropy_bits": h_bits,
            "entropy_exact": h_sym,
            "dyadic_verified": True,
            "state": state,
            "mirror_sentence": MIRROR_SENTENCE,
            "crt_address": addr,
            "crt_residues": list(crt.encode(addr)),
        })
    # Hard invariant from Ordered Action #2
    final = records[-1]
    assert final["state"] == "seeded"
    assert final["entropy_bits"] == 0.0
    assert len(final["next_token"]) == 1 and final["next_token"][0]["token_id"] == IM_START
    assert final["mirror_sentence"] == MIRROR_SENTENCE
    return records


def build_canonical_corpus() -> list[dict[str, Any]]:
    """Return the 24 canonical records (12 descending source + 12 ascending mirror)."""
    return build_source_ladder() + build_mirror_ladder()


# Deterministic dyadic expansion templates (all exact dyadic rationals)
_EXPANSION_DYADIC_SHAPES: tuple[tuple[str, ...], ...] = (
    ("1/2", "1/2"),
    ("1/2", "1/4", "1/4"),
    ("1/2", "1/4", "1/8", "1/8"),
    ("1/4", "1/4", "1/4", "1/4"),
    ("3/4", "1/4"),
    ("7/8", "1/8"),
    ("15/16", "1/16"),
    ("31/32", "1/32"),
    ("63/64", "1/64"),
    ("127/128", "1/128"),
    ("1/2", "1/8", "1/8", "1/8", "1/8"),
    ("1/4", "1/4", "1/8", "1/8", "1/8", "1/8"),
)


def build_expanded_corpus(target_count: int = 256, seed: float = 0.4123) -> list[dict[str, Any]]:
    """Deterministically expand the 24 canonical records to `target_count` sealed dyadic records.

    Uses kgirl.evolve.chaos.ChaosRNG (r=4) and FeigenbaumAnnealer checkpoints — zero PRNG.
    Records 0..23 are byte-identical to build_canonical_corpus().
    """
    canonical = build_canonical_corpus()
    if target_count < len(canonical):
        raise ValueError(f"target_count ({target_count}) must be >= {len(canonical)}")
    if target_count == len(canonical):
        return canonical

    annealer = FeigenbaumAnnealer()
    rng = annealer.make_rng(seed=seed)
    crt = CRTPrimeAddress()
    extra_needed = target_count - len(canonical)

    # Partition canonical parents by their true conjugate lens so expansion stays balanced
    # and preserves genuine semantic/stratum alignment (never decoupling label from content).
    lens_buckets: dict[str, list[dict[str, Any]]] = {name: [] for name in LENSES}
    for rec in canonical:
        lens_buckets[str(rec["lens"])].append(rec)

    records = list(canonical)
    for idx in range(extra_needed):
        lens = LENSES[idx % len(LENSES)]
        bucket = lens_buckets[lens]
        parent = bucket[(idx // len(LENSES)) % len(bucket)]
        r_val = annealer.r_at(idx, extra_needed)
        # Select dyadic profile deterministically via ChaosRNG
        shape_idx = int(rng.integers(len(_EXPANSION_DYADIC_SHAPES)))
        prob_strs = _EXPANSION_DYADIC_SHAPES[shape_idx]
        fracs = parse_dyadic_probs(prob_strs)
        h_bits = dyadic_entropy_bits(fracs)
        h_sym = dyadic_entropy_symbolic(fracs)
        state = (
            "almost still" if h_bits <= 0.12
            else "ending" if h_bits <= 0.35
            else "slowing" if h_bits <= 0.85
            else "alive"
        )
        direction = parent["direction"]
        next_block = [
            {
                "token_id": 40000 + idx * 17 + slot,
                "token": f"tok_{parent['rung']:02d}_{direction[:3]}_{idx:03d}_{slot}",
                "prob_fraction": f"{f.numerator}/{f.denominator}",
                "prob": float(f),
            }
            for slot, f in enumerate(fracs)
        ]
        addr = 100_000 + idx * 7 + (idx % 12)
        crt.assert_roundtrip(addr)
        records.append({
            "record_id": f"exp-{idx:03d}",
            "lane": "eos-expansion",
            "parent_id": parent["record_id"],
            "direction": direction,
            "rung": parent["rung"],
            "dim": parent["dim"],
            "space": parent["space"],
            "lens": lens,
            "anneal_r": r_val,
            "fact": parent["fact"],
            "fact_evidence": "L1",
            "estimate": parent["estimate"],
            "estimate_evidence": "L2",
            "prompt": f"[rung={parent['rung']:02d}|{direction}|r={r_val:.4f}] {parent['prompt']}",
            "next_token": next_block,
            "next_token_evidence": "L3",
            "entropy_bits": h_bits,
            "entropy_exact": h_sym,
            "dyadic_verified": True,
            "state": state,
            "crt_address": addr,
            "crt_residues": list(crt.encode(addr)),
        })
    return records


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        for rec in records:
            fh.write(canon_bytes(rec))
            fh.write(b"\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_corpus_artifacts(
    out_dir: str | Path,
    expand_count: int = 256,
    seed: float = 0.4123,
) -> dict[str, Any]:
    """Emit canonical (24) and expanded (256) JSONL corpora + sealed boundary manifests."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    source = build_source_ladder()
    mirror = build_mirror_ladder()
    canonical = source + mirror
    expanded = build_expanded_corpus(target_count=expand_count, seed=seed)

    source_manifest = build_manifest(source, metadata={"lane": "eos-source", "direction": "descending"})
    mirror_manifest = build_manifest(mirror, metadata={"lane": "eos-mirror", "direction": "ascending"})
    canonical_manifest = build_manifest(
        canonical,
        metadata={
            "lane": "eos-canonical-24",
            "source_root_sha256": source_manifest["root_sha256"],
            "mirror_root_sha256": mirror_manifest["root_sha256"],
            "mirror_sentence": MIRROR_SENTENCE,
            "kv_quant_assumption": "q8=0.65625 GiB / fp16=1.3125 GiB at 24K ctx (L2)",
        },
    )
    expanded_manifest = build_manifest(
        expanded,
        metadata={
            "lane": f"eos-expanded-{expand_count}",
            "canonical_root_sha256": canonical_manifest["root_sha256"],
            "seed": seed,
            "rng": "kgirl.evolve.chaos.ChaosRNG",
        },
    )

    corpus_path = out / "corpus.jsonl"
    manifest_path = out / "manifest.json"
    expanded_path = out / f"corpus_{expand_count}.jsonl"
    expanded_manifest_path = out / f"manifest_{expand_count}.json"

    write_jsonl(corpus_path, canonical)
    manifest_path.write_bytes(canon_bytes(canonical_manifest) + b"\n")
    write_jsonl(expanded_path, expanded)
    expanded_manifest_path.write_bytes(canon_bytes(expanded_manifest) + b"\n")

    return {
        "out_dir": str(out),
        "corpus_path": str(corpus_path),
        "manifest_path": str(manifest_path),
        "expanded_corpus_path": str(expanded_path),
        "expanded_manifest_path": str(expanded_manifest_path),
        "source_root_sha256": source_manifest["root_sha256"],
        "mirror_root_sha256": mirror_manifest["root_sha256"],
        "canonical_root_sha256": canonical_manifest["root_sha256"],
        "expanded_root_sha256": expanded_manifest["root_sha256"],
        "canonical_count": len(canonical),
        "expanded_count": len(expanded),
    }
