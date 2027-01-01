"""Canonical vessel manifest, stable fingerprinting, and staged atomic hotswap registry.

Integrates with ``kgirl.vessel.MatrixDB`` for a tamper-evident, hash-chained lifecycle ledger
inside an isolated scratch ``KGIRL_HOME``. Follows the atomic relative-symlink swap discipline
from ``kgirl.tauls.session_evolve``.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from kgirl.vessel.matrixdb import MatrixDB

from . import (
    CompatibilityError,
    HotswapError,
    ManifestValidationError,
    OverlayError,
    RollbackError,
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class ArtifactRef:
    """Identity-bearing artifact reference (excludes host paths and timestamps)."""

    logical_name: str
    role: str
    sha256: str
    byte_size: int
    shard_index: int = 0
    shard_count: int = 1


@dataclass(frozen=True)
class OverlaySpec:
    """Separately addressable overlay bound to a verified parent fingerprint."""

    overlay_id: str
    version: str
    kind: str  # "weight_delta" | "baked_obliteration_receipt" | "adapter_npz" | "whole_model_candidate"
    parent_fingerprint: str
    sha256: str
    byte_size: int
    target_layers: tuple[int, ...] = ()
    reversal_method: str = "detach_registry_ref"
    verified: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def identity_dict(self) -> dict[str, Any]:
        return {
            "overlay_id": self.overlay_id,
            "version": self.version,
            "kind": self.kind,
            "parent_fingerprint": self.parent_fingerprint,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "target_layers": list(self.target_layers),
        }


@dataclass(frozen=True)
class VesselManifest:
    """Canonical vessel definition.

    Host paths, timestamps, and request IDs are intentionally excluded from ``fingerprint()``.
    """

    vessel_id: str
    model_revision: str
    architecture: str
    artifacts: tuple[ArtifactRef, ...]
    tokenizer_sha256: str
    template_sha256: str
    backend_name: str
    backend_build: str
    runtime_settings: dict[str, Any]
    overlays: tuple[OverlaySpec, ...] = ()
    translation_map_version: str = "ref-v1"
    context_limit: int = 4096
    min_ram_bytes: int = 0
    min_vram_bytes: int = 0
    license: str = "mit"

    def identity_payload(self) -> dict[str, Any]:
        """Deterministic identity payload strictly excluding timestamps, host paths, and request IDs."""
        ordered_artifacts = sorted(
            (
                {
                    "logical_name": a.logical_name,
                    "role": a.role,
                    "sha256": a.sha256,
                    "byte_size": a.byte_size,
                    "shard_index": a.shard_index,
                    "shard_count": a.shard_count,
                }
                for a in self.artifacts
            ),
            key=lambda x: (x["role"], x["shard_index"], x["logical_name"], x["sha256"]),
        )
        ordered_overlays = [o.identity_dict() for o in self.overlays]
        return {
            "schema": "kgirl.flash1214.vessel_identity/v1",
            "model_revision": self.model_revision,
            "architecture": self.architecture,
            "artifacts": ordered_artifacts,
            "tokenizer_sha256": self.tokenizer_sha256,
            "template_sha256": self.template_sha256,
            "backend_name": self.backend_name,
            "backend_build": self.backend_build,
            "runtime_settings": self.runtime_settings,
            "overlays": ordered_overlays,
            "translation_map_version": self.translation_map_version,
            "context_limit": self.context_limit,
            "license": self.license,
        }

    def fingerprint(self) -> str:
        return hashlib.sha256(_canonical_json(self.identity_payload()).encode("utf-8")).hexdigest()

    def kv_compatibility_key(self) -> str:
        """Sessions and KV caches may only be reused when this key matches identically."""
        key_obj = {
            "fp": self.fingerprint(),
            "tokenizer_sha256": self.tokenizer_sha256,
            "template_sha256": self.template_sha256,
            "translation_map_version": self.translation_map_version,
            "overlays": [o.identity_dict() for o in self.overlays],
        }
        return hashlib.sha256(_canonical_json(key_obj).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        d = self.identity_payload()
        d["vessel_id"] = self.vessel_id
        d["fingerprint"] = self.fingerprint()
        d["kv_compatibility_key"] = self.kv_compatibility_key()
        d["min_ram_bytes"] = self.min_ram_bytes
        d["min_vram_bytes"] = self.min_vram_bytes
        return d


@dataclass(frozen=True)
class PinnedRequest:
    request_id: str
    vessel_id: str
    fingerprint: str
    kv_key: str
    translation_map_version: str


@dataclass(frozen=True)
class SwapResult:
    operation_id: str
    status: str  # "swapped" | "idempotent_replay" | "rolled_back"
    prior_fingerprint: str | None
    active_fingerprint: str | None
    drain_ms: float
    unload_ms: float
    load_ms: float
    ready_ms: float
    switch_ms: float
    total_interruption_ms: float
    ledger_head: str
    fault_injected: str | None = None
    error: str | None = None


class StagedVesselRegistry:
    """Isolated, atomic, fault-tested vessel registry backed by ``MatrixDB``."""

    ENTITY_NAME = "flash1214_registry"

    def __init__(
        self,
        root_dir: str | Path,
        *,
        supported_backends: set[str] | None = None,
        available_ram_bytes: int | None = None,
        available_vram_bytes: int | None = None,
        coexist_allowed: bool = False,
    ):
        self.root = Path(root_dir)
        self.vessels_dir = self.root / "vessels"
        self.candidates_dir = self.root / "candidates"
        self.active_link = self.root / "active"
        self.db_path = self.root / "registry.db"
        self.root.mkdir(parents=True, exist_ok=True)
        self.vessels_dir.mkdir(parents=True, exist_ok=True)
        self.candidates_dir.mkdir(parents=True, exist_ok=True)

        self.supported_backends = supported_backends or {"llama.cpp", "python-numpy-probe", "tokenizer-bridge"}
        self.available_ram_bytes = available_ram_bytes
        self.available_vram_bytes = available_vram_bytes
        self.coexist_allowed = coexist_allowed

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._draining = False
        self._db = MatrixDB(self.db_path)
        self._ensure_entity()
        self._manifests: dict[str, VesselManifest] = {}
        self._staged: set[str] = set()
        self._warmed: set[str] = set()
        self._in_flight: dict[str, PinnedRequest] = {}
        self._completed_ops: dict[str, SwapResult] = {}
        self._sessions: dict[str, str] = {}  # session_id -> kv_compatibility_key
        self._active_fp: str | None = self._read_active_fp()
        self._history: list[str] = [self._active_fp] if self._active_fp else []
        self._reload_persisted_manifests()

    def close(self) -> None:
        self._db.close()

    def _ensure_entity(self) -> None:
        try:
            self._db.create_entity(self.ENTITY_NAME, {"lane": "flash1214-hotswap"})
        except Exception:
            # Already exists on reopen.
            pass

    def _read_active_fp(self) -> str | None:
        if self.active_link.is_symlink():
            target = os.readlink(self.active_link)
            return Path(target).name
        return None

    def _reload_persisted_manifests(self) -> None:
        for child in sorted(self.vessels_dir.iterdir()):
            mf = child / "manifest.json"
            if mf.exists():
                try:
                    data = json.loads(mf.read_text(encoding="utf-8"))
                    m = self._manifest_from_dict(data)
                    self._manifests[m.fingerprint()] = m
                except Exception:
                    continue

    @staticmethod
    def _manifest_from_dict(d: dict[str, Any]) -> VesselManifest:
        arts = tuple(
            ArtifactRef(
                logical_name=a["logical_name"],
                role=a["role"],
                sha256=a["sha256"],
                byte_size=int(a["byte_size"]),
                shard_index=int(a.get("shard_index", 0)),
                shard_count=int(a.get("shard_count", 1)),
            )
            for a in d["artifacts"]
        )
        overlays = tuple(
            OverlaySpec(
                overlay_id=o["overlay_id"],
                version=o["version"],
                kind=o["kind"],
                parent_fingerprint=o["parent_fingerprint"],
                sha256=o["sha256"],
                byte_size=int(o["byte_size"]),
                target_layers=tuple(int(x) for x in o.get("target_layers", ())),
            )
            for o in d.get("overlays", ())
        )
        return VesselManifest(
            vessel_id=d["vessel_id"],
            model_revision=d["model_revision"],
            architecture=d["architecture"],
            artifacts=arts,
            tokenizer_sha256=d["tokenizer_sha256"],
            template_sha256=d["template_sha256"],
            backend_name=d["backend_name"],
            backend_build=d["backend_build"],
            runtime_settings=dict(d.get("runtime_settings", {})),
            overlays=overlays,
            translation_map_version=d.get("translation_map_version", "ref-v1"),
            context_limit=int(d.get("context_limit", 4096)),
            min_ram_bytes=int(d.get("min_ram_bytes", 0)),
            min_vram_bytes=int(d.get("min_vram_bytes", 0)),
            license=d.get("license", "mit"),
        )

    def _atomic_switch(self, fp: str) -> None:
        rel_target = Path("vessels") / fp
        tmp_link = self.root / f".active.tmp.{os.getpid()}"
        if tmp_link.exists() or tmp_link.is_symlink():
            tmp_link.unlink()
        os.symlink(str(rel_target), str(tmp_link))
        os.replace(str(tmp_link), str(self.active_link))

    def _append_event(self, event: str, payload: dict[str, Any]) -> str:
        ev = self._db.append(self.ENTITY_NAME, event, payload)
        return ev.hash

    def ledger_head(self) -> str:
        return self._db.head(self.ENTITY_NAME)

    def verify_ledger(self) -> tuple[bool, int]:
        res = self._db.verify(self.ENTITY_NAME)
        return bool(res["ok"]), int(res["length"])

    def verify_ledger_detail(self) -> dict[str, Any]:
        return dict(self._db.verify(self.ENTITY_NAME))

    def active_manifest(self) -> VesselManifest | None:
        with self._lock:
            if self._active_fp is None:
                return None
            return self._manifests.get(self._active_fp)

    # ------------------------------------------------------------------ validation

    def validate_manifest(
        self,
        manifest: VesselManifest,
        *,
        expected_parent_fp: str | None = None,
        source_paths: dict[str, Path] | None = None,
    ) -> dict[str, Any]:
        """Validate hashes, shard completeness, backend compatibility, tokenizer, overlay, and resources."""
        if not manifest.artifacts:
            raise ManifestValidationError("manifest contains zero artifacts")
        if len(manifest.tokenizer_sha256) != 64:
            raise ManifestValidationError(f"invalid tokenizer_sha256: {manifest.tokenizer_sha256!r}")
        if len(manifest.template_sha256) != 64:
            raise ManifestValidationError(f"invalid template_sha256: {manifest.template_sha256!r}")
        if manifest.backend_name not in self.supported_backends:
            raise CompatibilityError(f"unsupported backend {manifest.backend_name!r}")

        # Shard completeness per role.
        by_role: dict[str, list[ArtifactRef]] = {}
        for a in manifest.artifacts:
            if len(a.sha256) != 64 or not all(c in "0123456789abcdef" for c in a.sha256):
                raise ManifestValidationError(f"invalid sha256 on artifact {a.logical_name!r}")
            if a.byte_size <= 0:
                raise ManifestValidationError(f"non-positive byte_size on {a.logical_name!r}")
            if a.shard_count < 1 or not (0 <= a.shard_index < a.shard_count):
                raise ManifestValidationError(f"invalid shard index/count on {a.logical_name!r}")
            by_role.setdefault(a.role, []).append(a)

        for role, items in by_role.items():
            counts = {i.shard_count for i in items}
            if len(counts) != 1:
                raise ManifestValidationError(f"inconsistent shard_count for role {role!r}: {counts}")
            expected_count = next(iter(counts))
            indices = {i.shard_index for i in items}
            if indices != set(range(expected_count)):
                raise ManifestValidationError(
                    f"incomplete shard set for role {role!r}: got {sorted(indices)}, want 0..{expected_count - 1}"
                )

        # Optional live source hash verification (read-only).
        if source_paths:
            for a in manifest.artifacts:
                if a.logical_name in source_paths:
                    sp = source_paths[a.logical_name]
                    if not sp.exists():
                        raise ManifestValidationError(f"missing source file for {a.logical_name!r}: {sp}")
                    if sp.stat().st_size != a.byte_size:
                        raise ManifestValidationError(
                            f"byte_size mismatch for {a.logical_name!r}: {sp.stat().st_size} != {a.byte_size}"
                        )
                    h = hashlib.sha256()
                    with open(sp, "rb") as f:
                        while True:
                            chunk = f.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            h.update(chunk)
                    actual = h.hexdigest()
                    if actual != a.sha256:
                        raise ManifestValidationError(f"sha256 mismatch for {a.logical_name!r}: {actual} != {a.sha256}")

        # Overlay parent compatibility check.
        base_parent = expected_parent_fp
        for ov in manifest.overlays:
            if len(ov.sha256) != 64:
                raise OverlayError(f"invalid overlay sha256 on {ov.overlay_id!r}")
            if base_parent is not None and ov.parent_fingerprint != base_parent:
                raise CompatibilityError(
                    f"overlay {ov.overlay_id!r} targets parent {ov.parent_fingerprint[:12]}, "
                    f"expected {base_parent[:12]}"
                )

        # Resource checks.
        if self.available_ram_bytes is not None and manifest.min_ram_bytes > self.available_ram_bytes:
            raise ManifestValidationError(
                f"insufficient RAM: need {manifest.min_ram_bytes}, have {self.available_ram_bytes}"
            )
        if self.available_vram_bytes is not None and manifest.min_vram_bytes > self.available_vram_bytes:
            raise ManifestValidationError(
                f"insufficient VRAM: need {manifest.min_vram_bytes}, have {self.available_vram_bytes}"
            )

        return {"valid": True, "fingerprint": manifest.fingerprint(), "roles": sorted(by_role)}

    # ------------------------------------------------------------------ staging & activation

    def stage(
        self,
        manifest: VesselManifest,
        *,
        expected_parent_fp: str | None = None,
        source_paths: dict[str, Path] | None = None,
    ) -> str:
        with self._lock:
            self.validate_manifest(manifest, expected_parent_fp=expected_parent_fp, source_paths=source_paths)
            fp = manifest.fingerprint()
            vdir = self.vessels_dir / fp
            vdir.mkdir(parents=True, exist_ok=True)
            mp = vdir / "manifest.json"
            tmp = vdir / "manifest.json.tmp"
            tmp.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(mp)
            self._manifests[fp] = manifest
            self._staged.add(fp)
            self._append_event("stage", {"fp": fp, "vessel_id": manifest.vessel_id})
            return fp

    def warm(self, fp: str, *, warm_fn=None) -> float:
        t0 = time.perf_counter()
        with self._lock:
            if fp not in self._manifests:
                raise HotswapError(f"cannot warm unstaged vessel {fp}")
        if warm_fn is not None:
            warm_fn(self._manifests[fp])
        with self._lock:
            self._warmed.add(fp)
            self._append_event("warm", {"fp": fp})
        return (time.perf_counter() - t0) * 1000.0

    def drain_and_swap(
        self,
        operation_id: str,
        target_fp: str,
        *,
        ready_check=None,
        unload_fn=None,
        load_fn=None,
        inject_fault: str | None = None,
        drain_timeout_s: float = 2.0,
    ) -> SwapResult:
        """Idempotent, atomic hotswap with controlled drain/unload/load/ready and rollback on failure."""
        with self._lock:
            if operation_id in self._completed_ops:
                prev = self._completed_ops[operation_id]
                if prev.active_fingerprint == target_fp or prev.status == "rolled_back":
                    return SwapResult(
                        operation_id=operation_id,
                        status="idempotent_replay",
                        prior_fingerprint=prev.prior_fingerprint,
                        active_fingerprint=self._active_fp,
                        drain_ms=0.0,
                        unload_ms=0.0,
                        load_ms=0.0,
                        ready_ms=0.0,
                        switch_ms=0.0,
                        total_interruption_ms=0.0,
                        ledger_head=self.ledger_head(),
                        fault_injected=prev.fault_injected,
                        error=prev.error,
                    )
            if target_fp not in self._manifests:
                raise HotswapError(f"target vessel {target_fp} is not staged")

            prior_fp = self._active_fp
            t_start = time.perf_counter()

            # Check injected corrupt manifest fault BEFORE disturbing active route.
            if inject_fault == "corrupt_manifest":
                self._append_event("swap_rejected", {"op": operation_id, "fp": target_fp, "fault": inject_fault})
                res = SwapResult(
                    operation_id=operation_id,
                    status="rolled_back",
                    prior_fingerprint=prior_fp,
                    active_fingerprint=prior_fp,
                    drain_ms=0.0,
                    unload_ms=0.0,
                    load_ms=0.0,
                    ready_ms=0.0,
                    switch_ms=0.0,
                    total_interruption_ms=0.0,
                    ledger_head=self.ledger_head(),
                    fault_injected=inject_fault,
                    error="ManifestValidationError: injected corrupt manifest",
                )
                self._completed_ops[operation_id] = res
                return res

            if inject_fault == "incompatible_overlay":
                self._append_event("swap_rejected", {"op": operation_id, "fp": target_fp, "fault": inject_fault})
                res = SwapResult(
                    operation_id=operation_id,
                    status="rolled_back",
                    prior_fingerprint=prior_fp,
                    active_fingerprint=prior_fp,
                    drain_ms=0.0,
                    unload_ms=0.0,
                    load_ms=0.0,
                    ready_ms=0.0,
                    switch_ms=0.0,
                    total_interruption_ms=0.0,
                    ledger_head=self.ledger_head(),
                    fault_injected=inject_fault,
                    error="CompatibilityError: injected incompatible overlay",
                )
                self._completed_ops[operation_id] = res
                return res

            # 1. Drain in-flight requests pinned to prior vessel (releasing lock so completions finish).
            t_drain = time.perf_counter()
            deadline = t_drain + drain_timeout_s
            self._draining = True
            try:
                while self._in_flight:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    time.sleep(min(0.002, remaining))
                    self._cond.wait(timeout=min(0.002, max(0.0001, remaining)))
                drain_ms = (time.perf_counter() - t_drain) * 1000.0
                if self._in_flight:
                    raise HotswapError(f"drain timed out with {len(self._in_flight)} in-flight request(s)")
            finally:
                if self._in_flight:
                    self._draining = False
                    self._cond.notify_all()

            # 2. Unload prior vessel if two models cannot coexist.
            prior_unloaded = False
            unload_ms = 0.0
            if prior_fp is not None and not self.coexist_allowed:
                t_u = time.perf_counter()
                if unload_fn is not None:
                    unload_fn(self._manifests[prior_fp])
                    prior_unloaded = True
                unload_ms = (time.perf_counter() - t_u) * 1000.0

            # 3. Load candidate + 4. Readiness check.
            load_ms = 0.0
            ready_ms = 0.0
            switch_ms = 0.0
            try:
                t_l = time.perf_counter()
                if inject_fault == "load_failure":
                    raise HotswapError("injected backend load failure")
                if load_fn is not None:
                    load_fn(self._manifests[target_fp])
                load_ms = (time.perf_counter() - t_l) * 1000.0

                t_r = time.perf_counter()
                if inject_fault == "timeout":
                    raise HotswapError("injected readiness check timeout")
                if ready_check is not None:
                    ok = ready_check(self._manifests[target_fp])
                    if not ok:
                        raise HotswapError("candidate readiness check returned False")
                ready_ms = (time.perf_counter() - t_r) * 1000.0

                # 5. Atomic switch.
                t_s = time.perf_counter()
                self._atomic_switch(target_fp)
                if inject_fault == "interrupted_activation":
                    raise HotswapError("injected interrupted activation after symlink write")
                self._active_fp = target_fp
                self._history.append(target_fp)
                switch_ms = (time.perf_counter() - t_s) * 1000.0
                # Clear incompatible sessions from cache so stale KV cannot cross identities.
                new_kv = self._manifests[target_fp].kv_compatibility_key()
                self._sessions = {sid: k for sid, k in self._sessions.items() if k == new_kv}

                total_ms = (time.perf_counter() - t_start) * 1000.0
                head = self._append_event(
                    "activate",
                    {
                        "op": operation_id,
                        "prior_fp": prior_fp,
                        "active_fp": target_fp,
                        "interruption_ms": round(total_ms, 3),
                    },
                )
                res = SwapResult(
                    operation_id=operation_id,
                    status="swapped",
                    prior_fingerprint=prior_fp,
                    active_fingerprint=target_fp,
                    drain_ms=drain_ms,
                    unload_ms=unload_ms,
                    load_ms=load_ms,
                    ready_ms=ready_ms,
                    switch_ms=switch_ms,
                    total_interruption_ms=total_ms,
                    ledger_head=head,
                )
                self._completed_ops[operation_id] = res
                return res
            except Exception as exc:
                # Roll back atomically AND reload prior backend if it was unloaded.
                restore_err: str | None = None
                if prior_fp is not None:
                    self._atomic_switch(prior_fp)
                    self._active_fp = prior_fp
                    if prior_unloaded and load_fn is not None:
                        try:
                            load_fn(self._manifests[prior_fp])
                            if ready_check is not None and not ready_check(self._manifests[prior_fp]):
                                restore_err = "prior backend readiness check returned False during rollback"
                        except Exception as r_exc:
                            restore_err = f"prior backend reload failed: {r_exc}"
                elif self.active_link.is_symlink():
                    self.active_link.unlink()
                    self._active_fp = None
                total_ms = (time.perf_counter() - t_start) * 1000.0
                err_msg = str(exc) if restore_err is None else f"{exc}; {restore_err}"
                head = self._append_event(
                    "rollback_after_fault" if restore_err is None else "rollback_failed",
                    {
                        "op": operation_id,
                        "target_fp": target_fp,
                        "restored_fp": self._active_fp,
                        "fault": inject_fault,
                        "error": err_msg,
                    },
                )
                res = SwapResult(
                    operation_id=operation_id,
                    status="rolled_back" if restore_err is None else "rollback_failed",
                    prior_fingerprint=prior_fp,
                    active_fingerprint=self._active_fp,
                    drain_ms=drain_ms,
                    unload_ms=unload_ms,
                    load_ms=load_ms,
                    ready_ms=ready_ms,
                    switch_ms=switch_ms,
                    total_interruption_ms=total_ms,
                    ledger_head=head,
                    fault_injected=inject_fault,
                    error=err_msg,
                )
                self._completed_ops[operation_id] = res
                return res
            finally:
                self._draining = False
                self._cond.notify_all()

    def rollback(self, operation_id: str, target_fp: str | None = None) -> SwapResult:
        """Explicitly restore the previous vessel (or a specified prior staged fingerprint)."""
        with self._lock:
            prior_fp = self._active_fp
            if target_fp is None:
                # Find most recent distinct fingerprint in history.
                for fp in reversed(self._history):
                    if fp != prior_fp and fp in self._manifests:
                        target_fp = fp
                        break
            if target_fp is None or target_fp not in self._manifests:
                raise RollbackError("no valid prior vessel fingerprint available for rollback")
            t0 = time.perf_counter()
            self._atomic_switch(target_fp)
            self._active_fp = target_fp
            self._history.append(target_fp)
            new_kv = self._manifests[target_fp].kv_compatibility_key()
            self._sessions = {sid: k for sid, k in self._sessions.items() if k == new_kv}
            sw_ms = (time.perf_counter() - t0) * 1000.0
            head = self._append_event(
                "rollback",
                {"op": operation_id, "from_fp": prior_fp, "to_fp": target_fp, "switch_ms": round(sw_ms, 3)},
            )
            return SwapResult(
                operation_id=operation_id,
                status="swapped",
                prior_fingerprint=prior_fp,
                active_fingerprint=target_fp,
                drain_ms=0.0,
                unload_ms=0.0,
                load_ms=0.0,
                ready_ms=0.0,
                switch_ms=sw_ms,
                total_interruption_ms=sw_ms,
                ledger_head=head,
            )

    # ------------------------------------------------------------------ request pinning & KV isolation

    @contextmanager
    def pin_request(self, request_id: str, *, session_id: str | None = None) -> Iterator[PinnedRequest]:
        """Pin an in-flight request to one vessel fingerprint and translation version."""
        with self._lock:
            if self._draining:
                raise HotswapError("registry is draining for hotswap; retry after swap completes")
            m = self.active_manifest()
            if m is None:
                raise HotswapError("no active vessel")
            kv_key = m.kv_compatibility_key()
            if session_id is not None:
                bound = self._sessions.get(session_id)
                if bound is not None and bound != kv_key:
                    raise CompatibilityError(
                        f"session {session_id!r} KV key {bound[:12]} does not match active {kv_key[:12]}"
                    )
                self._sessions[session_id] = kv_key
            pin = PinnedRequest(
                request_id=request_id,
                vessel_id=m.vessel_id,
                fingerprint=m.fingerprint(),
                kv_key=kv_key,
                translation_map_version=m.translation_map_version,
            )
            self._in_flight[request_id] = pin
        try:
            yield pin
        finally:
            with self._cond:
                self._in_flight.pop(request_id, None)
                self._cond.notify_all()

    def bind_session_kv(self, session_id: str, kv_key: str) -> None:
        with self._lock:
            self._sessions[session_id] = kv_key

    # ------------------------------------------------------------------ overlays & candidate registry

    def attach_overlay(self, base_fp: str, overlay: OverlaySpec) -> VesselManifest:
        with self._lock:
            base = self._manifests.get(base_fp)
            if base is None:
                raise OverlayError(f"base vessel {base_fp} not staged")
            if not overlay.verified:
                raise OverlayError(f"overlay {overlay.overlay_id!r} is not verified; refusing attachment")
            if not overlay.reversal_method:
                raise OverlayError(f"overlay {overlay.overlay_id!r} lacks a reversal_method")
            if overlay.parent_fingerprint != base_fp:
                raise CompatibilityError(
                    f"overlay {overlay.overlay_id!r} parent {overlay.parent_fingerprint[:12]} != {base_fp[:12]}"
                )
            derived = VesselManifest(
                vessel_id=f"{base.vessel_id}+{overlay.overlay_id}",
                model_revision=base.model_revision,
                architecture=base.architecture,
                artifacts=base.artifacts,
                tokenizer_sha256=base.tokenizer_sha256,
                template_sha256=base.template_sha256,
                backend_name=base.backend_name,
                backend_build=base.backend_build,
                runtime_settings=base.runtime_settings,
                overlays=base.overlays + (overlay,),
                translation_map_version=base.translation_map_version,
                context_limit=base.context_limit,
                min_ram_bytes=base.min_ram_bytes,
                min_vram_bytes=base.min_vram_bytes,
                license=base.license,
            )
            self.stage(derived, expected_parent_fp=base_fp)
            self._append_event("overlay_attach", {"base_fp": base_fp, "overlay_id": overlay.overlay_id, "derived_fp": derived.fingerprint()})
            return derived

    def detach_overlay(self, derived_fp: str, overlay_id: str) -> VesselManifest:
        with self._lock:
            m = self._manifests.get(derived_fp)
            if m is None:
                raise OverlayError(f"vessel {derived_fp} not staged")
            kept = tuple(o for o in m.overlays if o.overlay_id != overlay_id)
            if len(kept) == len(m.overlays):
                raise OverlayError(f"overlay {overlay_id!r} not attached to {derived_fp[:12]}")
            restored = VesselManifest(
                vessel_id=m.vessel_id.replace(f"+{overlay_id}", ""),
                model_revision=m.model_revision,
                architecture=m.architecture,
                artifacts=m.artifacts,
                tokenizer_sha256=m.tokenizer_sha256,
                template_sha256=m.template_sha256,
                backend_name=m.backend_name,
                backend_build=m.backend_build,
                runtime_settings=m.runtime_settings,
                overlays=kept,
                translation_map_version=m.translation_map_version,
                context_limit=m.context_limit,
                min_ram_bytes=m.min_ram_bytes,
                min_vram_bytes=m.min_vram_bytes,
                license=m.license,
            )
            self.stage(restored)
            self._append_event("overlay_detach", {"derived_fp": derived_fp, "overlay_id": overlay_id, "restored_fp": restored.fingerprint()})
            return restored

    def promote_candidate(
        self,
        candidate_name: str,
        vessel_fp: str,
        *,
        gate_verdict: str,
        evidence_sha256: str,
        production_hold: bool = True,
    ) -> Path:
        """Promote a candidate inside the isolated candidate registry ONLY if gate_verdict == 'ACCEPT'."""
        if gate_verdict != "ACCEPT":
            raise CompatibilityError(f"refusing candidate promotion with gate_verdict={gate_verdict!r}")
        if (
            not candidate_name
            or "/" in candidate_name
            or "\\" in candidate_name
            or ".." in candidate_name
            or Path(candidate_name).name != candidate_name
        ):
            raise ManifestValidationError(f"invalid candidate_name: {candidate_name!r}")
        with self._lock:
            if vessel_fp not in self._manifests:
                raise HotswapError(f"cannot promote unstaged vessel {vessel_fp}")
            entry = {
                "candidate_name": candidate_name,
                "vessel_fingerprint": vessel_fp,
                "gate_verdict": gate_verdict,
                "evidence_sha256": evidence_sha256,
                "production_hold": production_hold,
                "manifest": self._manifests[vessel_fp].to_dict(),
            }
            out = (self.candidates_dir / f"{candidate_name}.json").resolve()
            if out.parent != self.candidates_dir.resolve():
                raise ManifestValidationError(f"candidate path escapes registry directory: {candidate_name!r}")
            tmp = out.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(entry, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(out)
            self._append_event("promote_candidate", {"name": candidate_name, "fp": vessel_fp, "production_hold": production_hold})
            return out
