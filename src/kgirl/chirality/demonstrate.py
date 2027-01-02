"""Concrete failure records for the demonstrate/review pane."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .cost import Cost


@dataclass(frozen=True)
class DemonstrateRecord:
    transition_id: str
    predicate: str
    expected: Any
    observed: Any
    traceback: str
    cost_charged: Cost
    evidence: str = "L0"
