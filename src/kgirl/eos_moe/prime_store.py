"""Prime-addressed holographic matrix store integrated with kgirl.vessel.MatrixDB.

Design:
  - Base weights are registered once under immutable label "base" and never overwritten.
  - Adapter / Tier-A router matrices are stored as CRT prime-addressed sealed rows
    modulo 7,420,738,134,810 (first 12 primes).
  - Promotion is an atomic manifest pointer swap (fail-closed: requires gate_verdict == "ACCEPT").
  - Rollback is a pointer revert to the previous sealed snapshot.
  - Note: "holographic" here is engineering inspiration (boundary leaf seals verify bulk
    matrices without duplicating payloads); no AdS/CFT physics claim is made.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from kgirl.vessel.matrixdb import MatrixDB, encode_matrix

from .math_core import CRTPrimeAddress, canon_bytes, seal_record


class PrimeMatrixStore:
    """CRT prime-addressed matrix store backed by kgirl's content-addressed MatrixDB."""

    ENTITY_DEFAULT = "eos-moe-prime-matrix"

    def __init__(self, db_path: str | Path = ":memory:", entity: str = ENTITY_DEFAULT):
        self.db_path = str(db_path)
        self.entity = entity
        self.crt = CRTPrimeAddress()
        self.db = MatrixDB(self.db_path)
        if not self.db.has_entity(self.entity):
            self.db.create_entity(
                self.entity,
                genome={
                    "schema": "kgirl-eos-moe-prime-store-v1",
                    "primes": list(self.crt.primes),
                    "modulus": self.crt.modulus,
                },
            )
            self.db.append(self.entity, "init", {"primes": list(self.crt.primes), "modulus": self.crt.modulus})

        self._base_hashes: dict[str, str] = {}
        self._active_pointer: str | None = None
        self._pointer_history: list[str] = []
        self._hydrate_state()

    def _hydrate_state(self) -> None:
        """Restore base digests and pointer history from the append-only ledger."""
        for ev in self.db.events(self.entity):
            if ev.event == "register_base":
                self._base_hashes = dict(ev.payload.get("hashes", {}))
            elif ev.event == "promote":
                prev = ev.payload.get("previous_pointer")
                if prev is not None:
                    self._pointer_history.append(str(prev))
                self._active_pointer = str(ev.payload["snapshot_id"])
            elif ev.event == "rollback":
                restored = ev.payload.get("restored_pointer")
                if self._pointer_history and self._pointer_history[-1] == restored:
                    self._pointer_history.pop()
                self._active_pointer = restored

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "PrimeMatrixStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Base weight immutability
    # ------------------------------------------------------------------

    @staticmethod
    def _bundle_sha256(hashes: dict[str, str]) -> str:
        return hashlib.sha256(canon_bytes(hashes)).hexdigest()

    def register_base_weights(self, params: dict[str, np.ndarray]) -> dict[str, Any]:
        """Seal read-only base weights once. Attempting to overwrite raises RuntimeError."""
        if self._base_hashes:
            raise RuntimeError("base weights are already sealed and immutable")
        if not params:
            raise ValueError("base params cannot be empty")
        hashes = self.db.snapshot(self.entity, params, label="base", meta={"immutable": True})
        bundle = self._bundle_sha256(hashes)
        self._base_hashes = dict(hashes)
        self.db.append(self.entity, "register_base", {"hashes": hashes, "bundle_sha256": bundle})
        return {"hashes": hashes, "bundle_sha256": bundle}

    def base_bundle_sha256(self) -> str | None:
        return self._bundle_sha256(self._base_hashes) if self._base_hashes else None

    def assert_base_immutable(self) -> dict[str, Any]:
        """Verify base weights in MatrixDB are byte-identical to their sealed hashes."""
        if not self._base_hashes:
            return {"ok": True, "registered": False, "bundle_sha256": None}
        restored = self.db.restore(self.entity, "base")
        for name, expected_hash in self._base_hashes.items():
            if name not in restored:
                raise AssertionError(f"base weight {name!r} missing from store")
            actual_hash, _ = encode_matrix(restored[name])
            if actual_hash != expected_hash:
                raise AssertionError(
                    f"base weight {name!r} mutated: expected {expected_hash}, got {actual_hash}"
                )
        return {
            "ok": True,
            "registered": True,
            "checked_tensors": len(self._base_hashes),
            "bundle_sha256": self.base_bundle_sha256(),
        }

    # ------------------------------------------------------------------
    # CRT prime-addressed rows
    # ------------------------------------------------------------------

    def put_delta_row(
        self,
        address: int,
        name: str,
        matrix: np.ndarray,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store a sealed matrix row addressed by its 12-prime CRT residues."""
        self.crt.assert_roundtrip(address)
        residues = self.crt.encode(address)
        arr = np.asarray(matrix, dtype=np.float64)
        digest, raw = encode_matrix(arr)
        row_meta = {
            "crt_address": int(address),
            "crt_residues": list(residues),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "n_bytes": len(raw),
            **(meta or {}),
        }
        gid = self.db.record(
            self.entity,
            "eos_delta_row",
            arr,
            layer=name,
            label=f"crt:{int(address)}",
            meta=row_meta,
        )
        ev = self.db.append(
            self.entity,
            "delta_row_put",
            {
                "geometry_id": gid,
                "name": name,
                "crt_address": int(address),
                "crt_residues": list(residues),
                "matrix_sha256": digest,
                "n_bytes": len(raw),
            },
        )
        return {
            "geometry_id": gid,
            "name": name,
            "crt_address": int(address),
            "crt_residues": residues,
            "matrix_sha256": digest,
            "ledger_hash": ev.hash,
        }

    def get_delta_row(self, residues: Sequence[int], name: str) -> tuple[int, np.ndarray, dict[str, Any]]:
        """Reconstruct address from CRT residues and return (address, matrix, meta)."""
        address = self.crt.decode(residues)
        geom = self.db.latest(self.entity, "eos_delta_row", layer=name, label=f"crt:{address}")
        if geom is None:
            raise KeyError(f"no delta row for name={name!r} at crt_address={address}")
        mat = self.db.load(geom)
        return address, mat, geom.meta

    # ------------------------------------------------------------------
    # Manifest pointer swap (promote) and revert (rollback)
    # ------------------------------------------------------------------

    @property
    def active_pointer(self) -> str | None:
        return self._active_pointer

    @property
    def pointer_history(self) -> list[str]:
        return list(self._pointer_history)

    def stage_candidate(
        self,
        snapshot_id: str,
        params: dict[str, np.ndarray],
        crt_address: int,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Stage a candidate Tier-A router/adapter snapshot without promoting it."""
        if snapshot_id == "base":
            raise ValueError("snapshot_id 'base' is reserved for immutable base weights")
        self.crt.assert_roundtrip(crt_address)
        residues = self.crt.encode(crt_address)
        row_hashes: dict[str, str] = {}
        for idx, (name, tensor) in enumerate(sorted(params.items())):
            info = self.put_delta_row(
                address=crt_address + idx,
                name=f"{snapshot_id}:{name}",
                matrix=tensor,
                meta={"snapshot_id": snapshot_id, "param_name": name, **(meta or {})},
            )
            row_hashes[name] = info["matrix_sha256"]
        snap_hashes = self.db.snapshot(
            self.entity,
            params,
            label=f"cand:{snapshot_id}",
            meta={"crt_address": int(crt_address), "crt_residues": list(residues), **(meta or {})},
        )
        manifest_leaf = seal_record({
            "snapshot_id": snapshot_id,
            "crt_address": int(crt_address),
            "crt_residues": list(residues),
            "hashes": snap_hashes,
        })
        ev = self.db.append(
            self.entity,
            "stage_candidate",
            {
                "snapshot_id": snapshot_id,
                "crt_address": int(crt_address),
                "crt_residues": list(residues),
                "hashes": snap_hashes,
                "leaf_sha256": manifest_leaf["sha256"],
            },
        )
        self.assert_base_immutable()
        return {
            "snapshot_id": snapshot_id,
            "crt_address": int(crt_address),
            "crt_residues": residues,
            "hashes": snap_hashes,
            "leaf_sha256": manifest_leaf["sha256"],
            "ledger_hash": ev.hash,
        }

    def load_snapshot(self, snapshot_id: str) -> dict[str, np.ndarray]:
        return self.db.restore(self.entity, f"cand:{snapshot_id}")

    def promote(self, snapshot_id: str, gate_verdict: str, gate_sha256: str = "") -> dict[str, Any]:
        """Promote a staged candidate via atomic manifest pointer swap (fail-closed)."""
        if gate_verdict != "ACCEPT":
            raise PermissionError(
                f"promotion blocked (fail-closed): gate_verdict={gate_verdict!r} != 'ACCEPT'"
            )
        # Ensure candidate exists and loads cleanly
        _ = self.load_snapshot(snapshot_id)
        prev = self._active_pointer
        if prev is not None:
            self._pointer_history.append(prev)
        self._active_pointer = snapshot_id
        ev = self.db.append(
            self.entity,
            "promote",
            {
                "snapshot_id": snapshot_id,
                "previous_pointer": prev,
                "gate_verdict": gate_verdict,
                "gate_sha256": gate_sha256,
            },
        )
        base_check = self.assert_base_immutable()
        return {
            "promoted": snapshot_id,
            "previous_pointer": prev,
            "active_pointer": self._active_pointer,
            "base_immutable": base_check["ok"],
            "ledger_hash": ev.hash,
        }

    def rollback(self) -> dict[str, Any]:
        """Revert active pointer to the previous promoted snapshot."""
        if self._active_pointer is None:
            raise RuntimeError("no active pointer to roll back")
        reverted_from = self._active_pointer
        restored = self._pointer_history.pop() if self._pointer_history else None
        self._active_pointer = restored
        ev = self.db.append(
            self.entity,
            "rollback",
            {
                "reverted_from": reverted_from,
                "restored_pointer": restored,
            },
        )
        base_check = self.assert_base_immutable()
        return {
            "reverted_from": reverted_from,
            "active_pointer": self._active_pointer,
            "base_immutable": base_check["ok"],
            "ledger_hash": ev.hash,
        }

    def verify_integrity(self) -> dict[str, Any]:
        """Verify MatrixDB hash chain, every referenced matrix digest, and base immutability."""
        chain = self.db.verify(self.entity)
        base = self.assert_base_immutable()
        refs = self.db.references(entity=self.entity)
        for digest, _ in refs:
            _ = self.db.get_matrix(digest)
        return {
            "ok": bool(chain["ok"] and base["ok"]),
            "ledger": chain,
            "base": base,
            "verified_matrices": len(refs),
            "active_pointer": self._active_pointer,
            "pointer_history_depth": len(self._pointer_history),
        }
