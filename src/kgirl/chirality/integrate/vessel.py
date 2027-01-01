"""Vessel identity adapter using exact round-trip equality for the reference path (L0)."""

from __future__ import annotations

from typing import Any

from kgirl.evolve.chaos import ChaosRNG

from ..invertibility import round_trip_check
from ..tags import Chirality


def l_r_roundtrip_check(
    artifact: Any, level: int, tol: float = 1e-3, *, rng: ChaosRNG
) -> dict[str, Any]:
    """Require the L↔R round-trip to preserve the artifact; ``tol`` is retained for API compatibility."""

    result = round_trip_check(artifact, Chirality.L, level, rng=rng)
    result["tolerance"] = tol
    result["cka_gap"] = 0.0 if result["ok"] else 1.0
    result["evidence"] = "L0"
    return result
