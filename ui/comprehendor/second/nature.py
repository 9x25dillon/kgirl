"""Persistent, local-only nature for the second-cursor being.

The store deliberately contains counters and derived visual traits only.  It does
not store prompts, microphone samples, hostnames, machine ids, or network data.
The host identity is hashed before it is written, so copying the application to a
different computer normally creates a different expression without exposing the
source material used to derive it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


SCHEMA = 1
_NATURE_PREFIX = "nature-"


def _read_machine_id() -> str:
    try:
        return Path("/etc/machine-id").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _identity_material() -> str:
    """What makes this computer itself. Only the machine id: names, kernel and
    Python versions change with updates, and it must not forget itself then."""
    return _read_machine_id() or platform.node()


def fingerprint(identity: str | None = None) -> str:
    """Hash an explicit test identity or coarse local system identity."""
    material = _identity_material() if identity is None else str(identity)
    return hashlib.sha256(
        ("comprehendor-second-v1\x00" + material).encode()
    ).hexdigest()


def _unit(seed: str, name: str) -> float:
    raw = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return int.from_bytes(raw[:8], "big") / float(2**64 - 1)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


@dataclass
class NatureState:
    schema: int
    system_fingerprint: str
    visits: int = 0
    interactions: int = 0
    affirmations: int = 0
    growth: float = 0.0
    # one mark per visit: which side you were on (-1..1), minutes together, voice
    marks: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NatureStore:
    """Small atomic JSON store for one computer's second-cursor nature."""

    def __init__(self, root: str | Path, *, system_identity: str | None = None):
        self.root = Path(root)
        self.system_fingerprint = fingerprint(system_identity)
        self.state_path = (
            self.root / f"{_NATURE_PREFIX}{self.system_fingerprint[:16]}.json"
        )
        self.state = NatureState(SCHEMA, self.system_fingerprint)

    def load(self) -> NatureState:
        if not self.state_path.exists():
            return self.state
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("nature state is not an object")
            if (
                raw.get("schema") != SCHEMA
                or raw.get("system_fingerprint") != self.system_fingerprint
            ):
                raise ValueError("nature state belongs to something else")
            marks = [
                [_clamp(a, -1, 1), max(0.0, float(b)), max(0.0, float(c))]
                for a, b, c in raw.get("marks", [])
            ]
            self.state = NatureState(
                schema=SCHEMA,
                system_fingerprint=self.system_fingerprint,
                visits=max(0, int(raw.get("visits", 0))),
                interactions=max(0, int(raw.get("interactions", 0))),
                affirmations=max(0, int(raw.get("affirmations", 0))),
                growth=_clamp(float(raw.get("growth", 0.0)), 0.0, 1.0),
                marks=marks,
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            # Damaged: set it aside under another name so no save can write over it.
            os.replace(
                self.state_path,
                self.state_path.with_suffix(f".unreadable-{time.time_ns()}.json"),
            )
            self.state = NatureState(SCHEMA, self.system_fingerprint)
        return self.state

    def _recompute_growth(self) -> None:
        raw = (
            0.08 * self.state.visits
            + 0.012 * self.state.interactions
            + 0.04 * self.state.affirmations
        )
        self.state.growth = _clamp(1.0 - pow(2.718281828459045, -raw), 0.0, 1.0)

    def save(self) -> NatureState:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass
        payload = json.dumps(self.state.to_dict(), sort_keys=True, indent=2) + "\n"
        fd, temporary = tempfile.mkstemp(
            prefix=".nature-", suffix=".tmp", dir=self.root
        )
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.state_path)
            try:
                directory_fd = os.open(self.root, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError:
                pass
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        return self.state

    def visit(self) -> NatureState:
        self.state.visits += 1
        self.state.marks.append([0.0, 0.0, 0.0])
        self._recompute_growth()
        return self.save()

    def mark(self, side: float, minutes: float, voice: float) -> None:
        """How the present visit is going. Written at the next save."""
        if self.state.marks:
            self.state.marks[-1] = [
                round(_clamp(side, -1, 1), 4),
                round(max(0.0, minutes), 4),
                round(max(0.0, voice), 4),
            ]

    def interaction(self) -> NatureState:
        self.state.interactions += 1
        self._recompute_growth()
        return self.save()

    def affirmation(self) -> NatureState:
        self.state.affirmations += 1
        self._recompute_growth()
        return self.save()

    def expression(self) -> dict[str, Any]:
        """Return stable per-system traits with bounded use-driven variation."""
        growth = self.state.growth
        seed = self.system_fingerprint
        bend = (_unit(seed, "bend") * 2.0 - 1.0) * (0.55 + 0.45 * growth)
        return {
            "identity": seed[:12],
            "traits": [round(_unit(seed, f"trait-{i}"), 6) for i in range(32)],
            "marks": [list(m) for m in self.state.marks],
            "growth": round(growth, 6),
            "hue": round(0.91 + _unit(seed, "hue") * 0.08, 6),
            "face_scale": round(0.92 + _unit(seed, "scale") * 0.12 + growth * 0.04, 6),
            "face_bend": round(bend, 6),
            "line_width": round(2.4 + _unit(seed, "line") * 1.3 + growth * 1.2, 6),
            "motion": round(0.82 + _unit(seed, "motion") * 0.36 + growth * 0.12, 6),
            "pulse": round(0.7 + _unit(seed, "pulse") * 0.7 + growth * 0.45, 6),
            "background_phase": round(_unit(seed, "background"), 6),
        }

    def uninstall(self, *, confirm: bool = False) -> bool:
        """Delete this install's nature files only after explicit confirmation."""
        if not confirm:
            return False
        if not self.root.exists():
            return True
        for path in self.root.glob(f"{_NATURE_PREFIX}*.json"):
            path.unlink(missing_ok=True)
        return True


def state_has_private_payload(payload: Mapping[str, Any]) -> bool:
    """Test helper: reject fields that would persist sensitive interaction data."""
    forbidden = {"prompt", "audio", "microphone", "hostname", "machine_id", "network"}
    return bool(forbidden.intersection(payload))


__all__ = [
    "NatureState",
    "NatureStore",
    "SCHEMA",
    "fingerprint",
    "state_has_private_payload",
]
