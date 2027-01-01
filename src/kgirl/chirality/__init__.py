"""Evidence-gated Irreversible Chirality Gradient (ICG) reference package.

The implementation is an operational information-transform proxy.  It does not
make physical claims about chirality, gravity, consciousness, or irreversibility.
"""

from .atomic import atomic_irreversible_section
from .binding import BindingResult, binding_test
from .cost import Cost, cost_mismatch, measure_energy
from .demonstrate import DemonstrateRecord
from .fidelity import FidelityTier, FidelityVerdict, fidelity_oracle
from .flotensuate import FlotensuateReport, flotensuate_rate
from .gradient import GradientResult, chirality_gradient
from .harmonic import HarmonicReport, harmonic_roundtrip
from .invertibility import opposite_chirality_inverse, round_trip_check
from .ledger import ChiralityLedger, LedgerEntry, MatrixDBLedger
from .retool import InverseBasis, retool_as_inverse_basis
from .split import DualStreams, reassemble, split_chirality
from .tags import Chirality, ChiralityTag, TaggedData, history_signature, tag_data

__all__ = [
    "BindingResult",
    "Chirality",
    "ChiralityLedger",
    "ChiralityTag",
    "Cost",
    "DemonstrateRecord",
    "DualStreams",
    "FidelityTier",
    "FidelityVerdict",
    "FlotensuateReport",
    "GradientResult",
    "HarmonicReport",
    "InverseBasis",
    "LedgerEntry",
    "MatrixDBLedger",
    "TaggedData",
    "atomic_irreversible_section",
    "binding_test",
    "chirality_gradient",
    "cost_mismatch",
    "fidelity_oracle",
    "flotensuate_rate",
    "history_signature",
    "harmonic_roundtrip",
    "measure_energy",
    "opposite_chirality_inverse",
    "reassemble",
    "retool_as_inverse_basis",
    "round_trip_check",
    "split_chirality",
    "tag_data",
]
