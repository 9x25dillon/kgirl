"""L0 data tags and canonical history signatures."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable


class Chirality(Enum):
    """The three permitted labels; ``LEFT`` and ``RIGHT`` are compatibility aliases."""

    L = "L"
    R = "R"
    NEUTRAL = "neutral"
    LEFT = "L"
    RIGHT = "R"


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, set):
        return sorted(value)
    raise TypeError(f"cannot canonicalise {type(value).__name__}")


def canonical_bytes(value: Any) -> bytes:
    """Return stable bytes for bytes, text, or JSON-compatible numeric data (L0)."""

    if isinstance(value, bytes):
        return b"bytes\0" + value
    if isinstance(value, bytearray):
        return b"bytes\0" + bytes(value)
    if isinstance(value, str):
        return b"text\0" + value.encode("utf-8")
    return b"json\0" + json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=_json_default,
    ).encode("utf-8")


def data_hash(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def history_signature(history: Iterable[str]) -> str:
    """Hash the ordered transformation history, including empty-history state (L0)."""

    digest = hashlib.sha256()
    for item in history:
        digest.update(str(item).encode("utf-8"))
        digest.update(b"\x1f")
    return digest.hexdigest()


@dataclass(frozen=True)
class ChiralityTag:
    chirality: Chirality
    compression_signature: str
    compression_level: int
    history_chain: tuple[str, ...] = ()
    evidence: str = "L0"

    def __post_init__(self) -> None:
        if self.compression_level < 0:
            raise ValueError("compression_level must be non-negative")
        if len(self.compression_signature) != 64:
            raise ValueError("compression_signature must be a SHA-256 hex digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "chirality": self.chirality.value,
            "compression_signature": self.compression_signature,
            "compression_level": self.compression_level,
            "history_chain": list(self.history_chain),
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class TaggedData:
    """An informational object plus its immutable ICG tag (L0)."""

    data: Any
    tag: ChiralityTag


def tag_data(
    data: Any, chirality: Chirality, compression_level: int, history: Iterable[str] = ()
) -> TaggedData:
    chain = tuple(history)
    chain = (f"input:{data_hash(data)}", *chain)
    return TaggedData(
        data,
        ChiralityTag(chirality, history_signature(chain), compression_level, chain),
    )
