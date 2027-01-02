"""Opposite-chirality round-trip checks."""

from __future__ import annotations

from typing import Any

from kgirl.evolve.chaos import ChaosRNG

from .compress import compress
from .retool import inverse_values, retool_as_inverse_basis
from .split import reassemble, split_chirality
from .tags import Chirality, canonical_bytes


def opposite_chirality_inverse(
    data: Any,
    source_chirality: Chirality,
    target_chirality: Chirality,
    compression_level: int,
    *,
    rng: ChaosRNG,
) -> Any:
    streams = split_chirality(data, source_chirality, rng)
    left = retool_as_inverse_basis(
        compress(streams.left, compression_level, rng),
        Chirality.R if source_chirality is not Chirality.R else Chirality.L,
        rng,
    )
    right = retool_as_inverse_basis(
        compress(streams.right, compression_level, rng),
        Chirality.L if source_chirality is not Chirality.L else Chirality.R,
        rng,
    )
    return reassemble(streams, inverse_values(left), inverse_values(right))


def round_trip_check(
    data: Any,
    source_chirality: Chirality = Chirality.L,
    compression_level: int = 1,
    *,
    rng: ChaosRNG,
) -> dict[str, Any]:
    recovered = opposite_chirality_inverse(
        data,
        source_chirality,
        Chirality.R if source_chirality is Chirality.L else Chirality.L,
        compression_level,
        rng=rng,
    )
    return {
        "ok": canonical_bytes(data) == canonical_bytes(recovered),
        "expected_hash": canonical_bytes(data).hex(),
        "observed_hash": canonical_bytes(recovered).hex(),
        "evidence": "L0",
    }
