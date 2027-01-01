"""A fake embedder for the memory tests: one fixed vector per word, a text is the sum of its words.

Words in the same synonym group share a dimension, so "car" and "automobile" are neighbours while no word is
shared. No model, no network."""

from __future__ import annotations

import re

import numpy as np

GROUPS = (
    ("car", "automobile", "vehicle"),
    ("bug", "defect", "fault"),
    ("money", "cash", "funds"),
    ("tea", "brew", "infusion"),
)
DIM = 16


def _dim(word: str) -> int:
    for i, g in enumerate(GROUPS):
        if word in g:
            return i
    return len(GROUPS) + (sum(map(ord, word)) % (DIM - len(GROUPS)))   # fixed per word, no RNG


class FakeEmbedder:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for k, t in enumerate(texts):
            t = t.removeprefix("search_document: ").removeprefix("search_query: ")
            for w in re.findall(r"[a-z]+", t.lower()):
                out[k, _dim(w)] += 1.0
        return out


class DownEmbedder:
    def __call__(self, texts):
        raise OSError("embedder is down")
