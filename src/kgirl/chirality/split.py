"""ChaosRNG-scheduled dual-stream splitting and exact reassembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kgirl.evolve.chaos import ChaosRNG

from .tags import Chirality


@dataclass(frozen=True)
class DualStreams:
    left: tuple[Any, ...]
    right: tuple[Any, ...]
    left_positions: tuple[int, ...]
    right_positions: tuple[int, ...]
    original_length: int
    container: str
    source_chirality: Chirality
    phase: int


def _items(data: Any) -> tuple[tuple[Any, ...], str]:
    if isinstance(data, bytes):
        return tuple(data), "bytes"
    if isinstance(data, str):
        return tuple(data), "str"
    try:
        return tuple(data), "tuple" if isinstance(data, tuple) else "list"
    except TypeError as exc:
        raise TypeError(
            "ICG reference path requires bytes, text, or an iterable sequence"
        ) from exc


def split_chirality(
    data: Any, source_chirality: Chirality, rng: ChaosRNG
) -> DualStreams:
    """Split by a ChaosRNG-selected parity while retaining positions for exact inversion (L0)."""

    values, container = _items(data)
    phase = int(rng.integers(2))
    left_positions = tuple(range(phase, len(values), 2))
    right_positions = tuple(range(1 - phase, len(values), 2))
    return DualStreams(
        tuple(values[i] for i in left_positions),
        tuple(values[i] for i in right_positions),
        left_positions,
        right_positions,
        len(values),
        container,
        source_chirality,
        phase,
    )


def reassemble(
    streams: DualStreams, left: tuple[Any, ...], right: tuple[Any, ...]
) -> Any:
    values = [None] * streams.original_length
    for position, value in zip(streams.left_positions, left):
        values[position] = value
    for position, value in zip(streams.right_positions, right):
        values[position] = value
    if streams.container == "bytes":
        return bytes(int(value) for value in values)
    if streams.container == "str":
        return "".join(str(value) for value in values)
    return tuple(values) if streams.container == "tuple" else values
