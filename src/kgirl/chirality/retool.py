"""Opposite-chirality inverse-basis wrappers."""

from __future__ import annotations

from dataclasses import dataclass

from kgirl.evolve.chaos import ChaosRNG

from .compress import CompressedStream, compress, decompress
from .tags import Chirality


@dataclass(frozen=True)
class InverseBasis:
    stream: CompressedStream
    for_chirality: Chirality
    retool_token: int


def retool_as_inverse_basis(
    stream: CompressedStream, for_chirality: Chirality, rng: ChaosRNG
) -> InverseBasis:
    """Mark a lossless compressed stream as the inverse basis for the opposite label (L0)."""

    return InverseBasis(stream, for_chirality, int(rng.integers(2_147_483_647)))


def inverse_values(basis: InverseBasis) -> tuple:
    return decompress(basis.stream)
