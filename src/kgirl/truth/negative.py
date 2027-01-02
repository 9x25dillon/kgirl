"""Append-only, hash-chained negative-result store."""

from __future__ import annotations

import hashlib
import json
import fcntl
import os
from pathlib import Path
from typing import Any, Mapping


class ChainIntegrityError(RuntimeError):
    """Raised when a disclosure ledger has been rewritten or truncated."""


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


class NegativeResultStore:
    """JSONL ledger with a tamper-evident hash chain.

    There is deliberately no update or delete operation. A correction is a new row.
    A sidecar seal detects ledger deletion/truncation. A legacy ledger without a
    seal is reported as unsealed and cannot be appended silently. If a process
    crashed after fsyncing a row but before fsyncing its seal, verify reports an
    interrupted append; ``recover_interrupted_append`` is the explicit repair.
    """

    GENESIS = "0" * 64

    def __init__(self, path: str | Path):
        self.path = Path(path)

    @property
    def seal_path(self) -> Path:
        """Append-only presence/continuity seal kept beside the JSONL ledger."""
        return Path(str(self.path) + ".seal")

    def _read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as handle:
            return self._read_handle(handle)

    @staticmethod
    def _reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant {value!r} is not permitted")

    @classmethod
    def _read_handle(cls, handle) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        handle.seek(0)
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, parse_constant=cls._reject_constant)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ChainIntegrityError(f"invalid JSON at line {line_no}") from exc
            if not isinstance(row, dict):
                raise ChainIntegrityError(f"ledger row {line_no} is not an object")
            rows.append(row)
        return rows

    @staticmethod
    def _fsync_dir(directory: Path) -> None:
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _verify_rows(rows: list[dict[str, Any]], genesis: str) -> str:
        previous = genesis
        for expected_seq, row in enumerate(rows, 1):
            if type(row.get("seq")) is not int or row["seq"] != expected_seq:
                raise ChainIntegrityError(f"sequence mismatch at row {expected_seq}")
            if row.get("prev_hash") != previous:
                raise ChainIntegrityError(
                    f"previous hash mismatch at row {expected_seq}"
                )
            expected_hash = NegativeResultStore._hash(row)
            if row.get("record_hash") != expected_hash:
                raise ChainIntegrityError(f"record hash mismatch at row {expected_seq}")
            previous = expected_hash
        return previous

    @classmethod
    def _seal_hash(cls, row: Mapping[str, Any]) -> str:
        body = {k: v for k, v in row.items() if k != "seal_hash"}
        return hashlib.sha256(_canonical(body)).hexdigest()

    @classmethod
    def _make_seal(cls, row: Mapping[str, Any], previous_seal: str) -> dict[str, Any]:
        seal = {
            "seq": row["seq"],
            "head": row["record_hash"],
            "prev_seal": previous_seal,
        }
        seal["seal_hash"] = cls._seal_hash(seal)
        return seal

    @classmethod
    def _read_seals(cls, path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line, parse_constant=cls._reject_constant)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ChainIntegrityError(
                        f"invalid seal JSON at line {line_no}"
                    ) from exc
                if not isinstance(row, dict):
                    raise ChainIntegrityError(f"seal row {line_no} is not an object")
                rows.append(row)
        previous = cls.GENESIS
        for expected_seq, row in enumerate(rows, 1):
            if type(row.get("seq")) is not int or row["seq"] != expected_seq:
                raise ChainIntegrityError(
                    f"seal sequence mismatch at row {expected_seq}"
                )
            if not isinstance(row.get("head"), str):
                raise ChainIntegrityError(f"invalid seal head at seq {expected_seq}")
            if row.get("prev_seal") != previous:
                raise ChainIntegrityError(
                    f"previous seal mismatch at seq {expected_seq}"
                )
            expected = cls._seal_hash(row)
            if row.get("seal_hash") != expected:
                raise ChainIntegrityError(f"seal hash mismatch at seq {expected_seq}")
            previous = expected
        return rows

    def _seal_state(
        self,
        rows: list[dict[str, Any]],
        head: str,
        seals: list[dict[str, Any]],
    ) -> str:
        if not seals:
            if self.seal_path.exists():
                raise ChainIntegrityError(
                    "seal file exists but contains no valid seal rows"
                )
            if (
                len(rows) == 1
                and rows[0].get("prev_hash") == self.GENESIS
                and self._hash(rows[0]) == rows[0].get("record_hash")
            ):
                return "UNSEALED_INITIAL"
            return "EMPTY" if not rows else "UNSEALED"
        last = seals[-1]
        if last.get("seq") == len(rows) and last.get("head") == head:
            return "SEALED"
        if (
            len(rows) == last.get("seq", -1) + 1
            and rows
            and rows[-1].get("prev_hash") == last.get("head")
            and self._hash(rows[-1]) == rows[-1].get("record_hash")
        ):
            return "INTERRUPTED_APPEND"
        raise ChainIntegrityError(
            "ledger deletion or truncation detected: JSONL does not match its append-only seal"
        )

    def _verify_seal_matches(self, rows: list[dict[str, Any]], head: str) -> str:
        return self._seal_state(rows, head, self._read_seals(self.seal_path))

    @classmethod
    def _hash(cls, row: Mapping[str, Any]) -> str:
        body = {k: v for k, v in row.items() if k != "record_hash"}
        return hashlib.sha256(_canonical(body)).hexdigest()

    def _verified_rows(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not self.path.exists():
            if self.seal_path.exists():
                raise ChainIntegrityError(
                    f"ledger deletion detected: {self.path} is missing but {self.seal_path} remains"
                )
            return [], {
                "ok": True,
                "count": 0,
                "head": self.GENESIS,
                "sealed": False,
                "status": "EMPTY",
            }
        with self.path.open("r", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
            try:
                rows = self._read_handle(handle)
                previous = self._verify_rows(rows, self.GENESIS)
                state = self._verify_seal_matches(rows, previous)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        result = {
            "ok": state in {"SEALED", "EMPTY"},
            "count": len(rows),
            "head": previous,
            "sealed": state == "SEALED",
            "status": state,
        }
        if state == "UNSEALED":
            result["warning"] = (
                "ledger rows predate the append-only seal; owner review is required "
                "and no seal was created automatically"
            )
        elif state == "UNSEALED_INITIAL":
            result["warning"] = (
                "a single ledger row has no seal; this is indistinguishable from a "
                "1-row legacy ledger with a deleted .seal, so review the row before "
                "calling recover_interrupted_append()"
            )
        elif state == "INTERRUPTED_APPEND":
            result["warning"] = (
                "a valid ledger row is ahead of the last seal; call "
                "recover_interrupted_append() after reviewing the row"
            )
        return rows, result

    def verify(self) -> dict[str, Any]:
        return self._verified_rows()[1]

    def append(self, record: Mapping[str, Any]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists() and self.seal_path.exists():
            raise ChainIntegrityError(
                f"ledger deletion detected: {self.path} is missing but {self.seal_path} remains"
            )
        created_ledger = not self.path.exists()
        with self.path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                rows = self._read_handle(handle)
                previous = self._verify_rows(rows, self.GENESIS)
                state = self._verify_seal_matches(rows, previous)
                if state not in {"SEALED", "EMPTY"}:
                    raise ChainIntegrityError(
                        f"ledger is {state.lower()}; review it and use the explicit recovery path before appending"
                    )
                row = dict(record)
                row["seq"] = len(rows) + 1
                row["prev_hash"] = rows[-1]["record_hash"] if rows else self.GENESIS
                row["record_hash"] = self._hash(row)
                encoded = (
                    json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)
                    + "\n"
                )
                handle.seek(0, os.SEEK_END)
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
                seals = self._read_seals(self.seal_path)
                created_seal = not self.seal_path.exists()
                seal_row = self._make_seal(
                    row, seals[-1]["seal_hash"] if seals else self.GENESIS
                )
                with self.seal_path.open("a", encoding="utf-8") as seal:
                    seal.write(
                        json.dumps(seal_row, sort_keys=True, allow_nan=False) + "\n"
                    )
                    seal.flush()
                    os.fsync(seal.fileno())
                if created_ledger or created_seal:
                    self._fsync_dir(self.path.parent)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return row

    def recover_interrupted_append(self) -> dict[str, Any]:
        """Seal one already-fsynced ledger row after an interrupted append.

        Recovery is explicit: this method never runs from ``verify`` or ``append``.
        It is valid only when the ledger has exactly one verified row beyond the
        last valid seal and therefore cannot silently bless an arbitrary rewrite.
        """
        if not self.path.exists():
            raise ChainIntegrityError("no interrupted append is recoverable")
        with self.path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                rows = self._read_handle(handle)
                head = self._verify_rows(rows, self.GENESIS)
                seals = self._read_seals(self.seal_path)
                state = self._seal_state(rows, head, seals)
                if state not in {"UNSEALED_INITIAL", "INTERRUPTED_APPEND"}:
                    raise ChainIntegrityError(
                        f"explicit recovery requires an unsealed interrupted append, got {state}"
                    )
                previous_seal = seals[-1]["seal_hash"] if seals else self.GENESIS
                created_seal = not self.seal_path.exists()
                seal_row = self._make_seal(rows[-1], previous_seal)
                with self.seal_path.open("a", encoding="utf-8") as seal:
                    seal.write(
                        json.dumps(seal_row, sort_keys=True, allow_nan=False) + "\n"
                    )
                    seal.flush()
                    os.fsync(seal.fileno())
                if created_seal:
                    self._fsync_dir(self.path.parent)
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return {"recovered": True, "seq": seal_row["seq"], "head": seal_row["head"]}

    def append_fail(self, **record: Any) -> dict[str, Any]:
        record["status"] = "FAIL"
        return self.append(record)

    def records(self) -> list[dict[str, Any]]:
        rows, result = self._verified_rows()
        if not result["ok"]:
            warning = result.get("warning", "owner review required")
            raise ChainIntegrityError(f"ledger is {result['status']}: {warning}")
        return rows

    def audit(self, action_id: str) -> list[dict[str, Any]]:
        return [row for row in self.records() if row.get("action_id") == action_id]

    def export(self, *, since_seq: int = 1) -> list[dict[str, Any]]:
        return [row for row in self.records() if int(row["seq"]) >= since_seq]

    def fail_count(self) -> int:
        return sum(row.get("status") == "FAIL" for row in self.records())
