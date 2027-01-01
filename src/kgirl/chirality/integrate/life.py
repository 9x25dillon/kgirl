"""Algorithmic-Life entropy-band adapter (L1 operational proxy)."""

from __future__ import annotations


def entropy_band_check(
    entropy_delta: float, steady_state_volume: float, tolerance: float = 0.10
) -> dict[str, float | bool | str]:
    if steady_state_volume < 0 or tolerance < 0:
        raise ValueError("steady_state_volume and tolerance must be non-negative")
    band = max(1e-12, abs(steady_state_volume) * tolerance)
    return {
        "ok": abs(entropy_delta) <= band,
        "delta": entropy_delta,
        "band": band,
        "evidence": "L1",
    }
