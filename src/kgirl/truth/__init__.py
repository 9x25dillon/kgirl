"""girl.truth — protective disclosure kernel for agency, evidence, and user control."""

from .demonstrate import DemonstrateRecord
from .disclosure import DisclosureKernel
from .evidence import EvidenceError, EvidenceLevel, EvidenceTag, assert_trainable, lint_record
from .envelope import ThresholdDriftError, TruthEnvelope
from .ledger_bridge import DisclosureLedgerBridge
from .negative import ChainIntegrityError, NegativeResultStore

__all__ = [
    "ChainIntegrityError",
    "DemonstrateRecord",
    "DisclosureKernel",
    "DisclosureLedgerBridge",
    "EvidenceError",
    "EvidenceLevel",
    "EvidenceTag",
    "NegativeResultStore",
    "ThresholdDriftError",
    "TruthEnvelope",
    "assert_trainable",
    "lint_record",
]
