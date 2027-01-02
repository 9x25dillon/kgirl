"""Dual-mind orchestrator: evolving learner (Mind A) + agentic harness (Mind B)."""

from .config import DualConfig
from .ledger import DualLedger

__version__ = "0.1.0"

__all__ = ["DualConfig", "DualLedger", "__version__"]
