"""CPU-only idiom expert benchmark and byte 5-gram control."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class IdiomScore:
    seed: float
    bits_per_byte: float
    samples: int

def _entropy(counts: Counter, total: int) -> float:
    return -sum((n/total) * math.log2(n/total) for n in counts.values() if n) if total else 0.0

def byte5gram_score(text: bytes, seed: float = 0.1618033988749895) -> IdiomScore:
    if not isinstance(text, bytes): text = text.encode("utf-8")
    counts = Counter(text[i:i+5] for i in range(max(0, len(text)-4)))
    total = sum(counts.values())
    return IdiomScore(float(seed), _entropy(counts, total), total)

def score_holdout(samples: list[bytes], seeds: tuple[float, ...] = (
    0.1618033988749895, 0.4142135623730951, 0.7320508075688772)) -> list[IdiomScore]:
    return [byte5gram_score(b"".join(samples), seed) for seed in seeds]
