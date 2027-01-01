from __future__ import annotations
import re
from typing import Iterable
_DIM = 4096
_WORD = re.compile(r"[A-Za-z0-9_]+")

def _fnv1a(text: str) -> int:
    h = 2166136261
    for byte in text.encode("utf-8", "replace"):
        h ^= byte; h = (h * 16777619) & 0xffffffff
    return h

def extract(text: str, operation: str = "", candidates: Iterable[str] = ()) -> tuple[float, ...]:
    values = [0.0] * _DIM
    tokens = [m.group(0).lower() for m in _WORD.finditer(text)]
    grams = tokens + [f"{a}:{b}" for a, b in zip(tokens, tokens[1:])]
    grams += [f"op:{operation.lower()}"] + [f"candidate:{c}" for c in candidates]
    for gram in grams:
        values[_fnv1a(gram) % _DIM] += 1.0
    norm = sum(v * v for v in values) ** 0.5
    return tuple(v / norm for v in values) if norm else tuple(values)

def cosine(a: Iterable[float], b: Iterable[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
