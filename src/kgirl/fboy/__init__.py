"""FboY: mixture-addressed adaptive architecture on a single low-loss weight basin.

Flat three-corner implementation (Phases F0-F5). Nested multi-scale FboY (F6) is deferred.
Randomness exclusively uses ``kgirl.tauls.chaos`` (ChaosRNG logistic map r=4).
"""

from __future__ import annotations

__all__ = [
    "__version__",
    "FboyError",
    "BasinViolationError",
    "AddressError",
    "SelfModelViolationError",
    "FpcAbortError",
    "DeferredPhaseError",
    "ProvenanceError",
    "ContextModeError",
    "SceneDocumentError",
    "ToolError",
]

__version__ = "0.1.0"


class FboyError(RuntimeError):
    """Base typed error for FboY."""


class BasinViolationError(FboyError):
    """Raised when a corner or mixture departs from the measured low-loss basin."""


class AddressError(FboyError):
    """Raised on invalid base-3 digit sequences or pruning errors."""


class SelfModelViolationError(FboyError):
    """Raised on attempted direct external mutation of the read-only self-model."""


class FpcAbortError(FboyError):
    """Raised when an FPC maintenance cycle aborts and restores its snapshot."""


class DeferredPhaseError(FboyError):
    """Raised when deferred F6 (nested multi-scale) functionality is requested."""


from .sobinlex import ContextModeError, ProvenanceError, SceneDocumentError  # noqa: E402
from .sobinlex_catalog import ToolError  # noqa: E402
