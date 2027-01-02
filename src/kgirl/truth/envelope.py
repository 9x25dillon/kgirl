"""Signed policy envelope for disclosure and threshold locking."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Mapping


class ThresholdDriftError(RuntimeError):
    """Raised when a run changes a locked threshold without a new envelope."""


@dataclass(frozen=True)
class TruthEnvelope:
    version: int = 1
    require_negative_results: bool = True
    forbid_threshold_drift: bool = True
    require_evidence_tag: bool = True
    max_claim_level_without_measurement: str = "L2"
    disclosure_timeout_seconds: int = 30
    allow_user_override: bool = True
    preserve_chirality_cost: bool = True
    thresholds: dict[str, Any] = field(default_factory=dict)
    signer: str | None = None
    signature: str | None = None

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version < 1:
            raise ValueError("TruthEnvelope.version must be a positive integer")
        if (
            type(self.disclosure_timeout_seconds) is not int
            or self.disclosure_timeout_seconds <= 0
        ):
            raise ValueError("disclosure_timeout_seconds must be a positive integer")
        for flag in (
            "require_negative_results",
            "forbid_threshold_drift",
            "require_evidence_tag",
            "allow_user_override",
            "preserve_chirality_cost",
        ):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"TruthEnvelope.{flag} must be a bool")
        # Strongest (lowest-index) claim level that may omit measured fields;
        # every strictly stronger level (<) requires a finite numeric measurement.
        # L0 always requires measurement and a seed, so only L1/L2/L3 are valid here.
        if self.max_claim_level_without_measurement not in {"L1", "L2", "L3"}:
            raise ValueError(
                "max_claim_level_without_measurement must be L1, L2, or L3 "
                "(L0 always requires measurement and a seed)"
            )
        object.__setattr__(self, "thresholds", dict(self.thresholds))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "TruthEnvelope":
        fields = {
            "version",
            "require_negative_results",
            "forbid_threshold_drift",
            "require_evidence_tag",
            "max_claim_level_without_measurement",
            "disclosure_timeout_seconds",
            "allow_user_override",
            "preserve_chirality_cost",
            "thresholds",
            "signer",
            "signature",
        }
        values = {k: data[k] for k in fields if k in data}
        values["thresholds"] = dict(values.get("thresholds", {}))
        return cls(**values)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TruthEnvelope":
        """Read the simple scalar/mapping envelope format without a YAML dependency."""
        values: dict[str, Any] = {}
        thresholds: dict[str, Any] = {}
        in_thresholds = False
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            if line.strip() == "thresholds:":
                in_thresholds = True
                continue
            if line.startswith("  ") and in_thresholds:
                key, value = line.strip().split(":", 1)
                thresholds[key.strip()] = _scalar(value.strip())
                continue
            in_thresholds = False
            key, value = line.split(":", 1)
            values[key.strip()] = _scalar(value.strip())
        values["thresholds"] = thresholds
        return cls.from_mapping(values)

    def check_threshold(self, name: str | None, value: Any) -> None:
        if not name or not self.forbid_threshold_drift:
            return
        if name not in self.thresholds:
            raise ThresholdDriftError(
                f"threshold {name!r} is not registered in envelope v{self.version}"
            )
        locked = self.thresholds[name]
        if (type(locked) is bool) != (type(value) is bool) or locked != value:
            raise ThresholdDriftError(
                f"threshold drift for {name!r}: locked={locked!r}, observed={value!r}"
            )

    @property
    def is_signed(self) -> bool:
        return bool(
            isinstance(self.signer, str)
            and isinstance(self.signature, str)
            and self.signer.strip()
            and self.signature.strip()
        )

    def signing_payload(self) -> str:
        """Stable payload for an external owner signature; no fake crypto is inferred here."""
        body = self.to_dict()
        body["signer"] = None
        body["signature"] = None
        return json.dumps(body, sort_keys=True, separators=(",", ":"))

    def signing_digest(self) -> str:
        return hashlib.sha256(self.signing_payload().encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def _scalar(value: str) -> Any:
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value in {"null", "None"}:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value.strip("'\"")
