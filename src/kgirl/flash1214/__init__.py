"""Isolated DeepSeek-V4.1-Flash-1214 (Cloudroom) hotswap integration lane for kgirl.

Provides:
- Pure-stdlib GGUF v3 inspection, LFS pointer verification, BF16/F32 tensor slice reading,
  and DeepSeek-V4.1 tokenizer/chat-template extraction (``gguf_inspect``).
- Canonical vessel manifest fingerprinting and staged atomic hotswap/rollback integrated with
  ``kgirl.vessel.MatrixDB`` (``vessel_registry``).
- Active bidirectional cross-tokenizer translation with streaming boundary safety, structural
  control-token isolation, context-budget enforcement, and validated mapping discovery (``translator``).
- Recipe feasibility matrix and reversible pure-NumPy BF16 adapter training probe (``recipes``).
- Paired A/B/C/D evaluation harness integrated with ``kgirl.temper.gate``, exact paired McNemar,
  Wilson lower bound, and ChaosRNG r=4 sealed replay (``eval_temper``).
"""

from __future__ import annotations

__all__ = [
    "__version__",
    "Flash1214Error",
    "ManifestValidationError",
    "CompatibilityError",
    "HotswapError",
    "OverlayError",
    "RollbackError",
    "TranslationError",
    "UnsupportedControlTokenError",
    "ContextOverflowError",
    "NormalizationError",
]

__version__ = "0.1.0"


class Flash1214Error(RuntimeError):
    """Base typed error for the Flash-1214 integration lane."""


class ManifestValidationError(Flash1214Error):
    """Raised when a vessel manifest, hash, shard set, or resource check fails."""


class CompatibilityError(Flash1214Error):
    """Raised when backend, tokenizer, overlay, or pinned KV/session identities mismatch."""


class HotswapError(Flash1214Error):
    """Raised when staging, warming, readiness, or atomic activation fails."""


class OverlayError(Flash1214Error):
    """Raised when attaching, validating, or detaching an overlay fails."""


class RollbackError(Flash1214Error):
    """Raised when restoring a prior vessel state fails."""


class TranslationError(Flash1214Error):
    """Base typed error for bidirectional token translation."""


class UnsupportedControlTokenError(TranslationError):
    """Raised when a privileged control token cannot be preserved safely."""


class ContextOverflowError(TranslationError):
    """Raised when translated tokens exceed the destination context budget."""


class NormalizationError(TranslationError):
    """Raised when byte-preserving or normalization contracts cannot be satisfied."""
