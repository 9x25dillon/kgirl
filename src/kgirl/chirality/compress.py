"""Lossless stream compression used by the reference gradient."""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from typing import Any

from kgirl.evolve.chaos import ChaosRNG


@dataclass(frozen=True)
class CompressedStream:
    values: tuple[Any, ...]
    compression_level: int
    schedule_token: int
    packed: bytes


def compress(values: tuple[Any, ...], level: int, rng: ChaosRNG) -> CompressedStream:
    """Compress one stream independently; the schedule token is ChaosRNG-derived (L0)."""

    if level < 0:
        raise ValueError("compression level must be non-negative")
    payload = json.dumps(
        list(values), ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    packed = zlib.compress(payload, min(9, max(0, level)))
    token = int(rng.integers(2_147_483_647))
    return CompressedStream(tuple(values), level, token, packed)


def decompress(stream: CompressedStream) -> tuple[Any, ...]:
    payload = zlib.decompress(stream.packed)
    values = json.loads(payload.decode("utf-8"))
    return tuple(values)
