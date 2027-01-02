"""SEQUENCE-MoE (eos_moe): deterministic dyadic corpus, entropy governor,
Feigenbaum annealer, CRT prime-addressed matrix store, concentration guard,
and Tier-A retrieval-MoE router.

Evidence levels:
- L0: executed and observed
- L1: published mathematical / architectural fact
- L2: rounded or configured estimate
- L3: illustrative construction (never measured logits)
"""
from __future__ import annotations

from .constants import (
    ANNEAL_CHECKPOINTS,
    CANONICAL_CONSTANTS,
    CRT_MOD,
    HIDDEN,
    IM_END,
    IM_START,
    MIRROR_SENTENCE,
    PRIMES,
    SOURCE_SENTENCE,
    VOCAB,
    verify_canonical_constants,
)
from .corpus import (
    LENSES,
    build_canonical_corpus,
    build_expanded_corpus,
    build_mirror_ladder,
    build_source_ladder,
    write_corpus_artifacts,
)
from .gates import run_gates
from .math_core import (
    ConcentrationGuard,
    CRTPrimeAddress,
    EntropyGovernor,
    FeigenbaumAnnealer,
    GovernorBands,
    build_manifest,
    canon_bytes,
    crt_decode,
    crt_encode,
    dyadic_entropy_bits,
    exact_pure_dyadic_entropy,
    seal_record,
    verify_manifest,
)
from .prime_store import PrimeMatrixStore
from .router import RetrievalMoERouter

__all__ = [
    "ANNEAL_CHECKPOINTS",
    "CANONICAL_CONSTANTS",
    "CRT_MOD",
    "HIDDEN",
    "IM_END",
    "IM_START",
    "LENSES",
    "MIRROR_SENTENCE",
    "PRIMES",
    "SOURCE_SENTENCE",
    "VOCAB",
    "ConcentrationGuard",
    "CRTPrimeAddress",
    "EntropyGovernor",
    "FeigenbaumAnnealer",
    "GovernorBands",
    "PrimeMatrixStore",
    "RetrievalMoERouter",
    "build_canonical_corpus",
    "build_expanded_corpus",
    "build_manifest",
    "build_mirror_ladder",
    "build_source_ladder",
    "canon_bytes",
    "crt_decode",
    "crt_encode",
    "dyadic_entropy_bits",
    "exact_pure_dyadic_entropy",
    "run_gates",
    "seal_record",
    "verify_canonical_constants",
    "verify_manifest",
    "write_corpus_artifacts",
]
