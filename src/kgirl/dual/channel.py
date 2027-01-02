"""B→A learning channel: verified trajectories and drills become zero-leak SFT for Mind A.

Harness SFT exports (already verified by the harness) pass through deduplicated.
kgirl-teach drill results are untrusted (the drill verifier is known unreliable) and are
included ONLY after the Qwen4 judge re-verifies each solution. The leak screen compares
against the held-out TEMPER Stage-2 suite and fails closed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from kgirl.tauls.data import iter_sft
from kgirl.temper import gate as temper_gate
from kgirl.temper.suite import build_stage2_suite

from .config import DualConfig
from .ledger import DualLedger

JUDGE_VERIFY_SYSTEM = (
    "You are a strict code judge. Decide whether the solution correctly solves the task. "
    "Reply with exactly PASS or FAIL followed by one short sentence."
)


def _row_text(r: dict) -> str:
    return json.dumps(r, sort_keys=True, ensure_ascii=False)


def _chat_scope_allowed(scope: str) -> bool:
    """Allow only explicit kgirl work scopes for automatic chat training export."""
    return scope == "kgirl" or (
        scope.startswith("kgirl-") and not scope.startswith("kgirl-agent-sandbox")
    )


def _judge_verify(judge, task: str, code: str) -> bool:
    from kgirl.harness.llm.base import Message

    out = judge.complete(
        JUDGE_VERIFY_SYSTEM,
        [Message("user", f"Task:\n{task}\n\nSolution:\n{code}\n\nVerdict?")],
        max_tokens=64,
        temperature=0.0,
    )
    return out.text.strip().upper().startswith("PASS")


def collect(
    cfg: DualConfig,
    *,
    sft_sources: tuple[str | Path, ...] = (),
    teach_results: str | Path | None = None,
    judge=None,
    ledger: DualLedger | None = None,
    log: Callable = print,
) -> dict[str, Any]:
    out_dir = cfg.home / "channel"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    seen: set[str] = set()
    from_harness = from_drills = judge_rejected = 0

    def add(r: dict, origin: str) -> bool:
        nonlocal from_harness, from_drills
        key = hashlib.sha256(_row_text(r).encode("utf-8")).hexdigest()
        if key in seen:
            return False
        seen.add(key)
        rows.append(r)
        if origin == "harness":
            from_harness += 1
        else:
            from_drills += 1
        return True

    for src in sft_sources:
        for line in Path(src).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if isinstance(r, dict):
                    add(r, "harness")
    if not sft_sources and teach_results is None:
        auto = _auto_export_chats(cfg, out_dir, log)
        if auto is not None:
            for line in auto.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if isinstance(r, dict):
                        add(r, "harness")
    from_sources: dict[str, int] = {}
    for src in sorted(
        (cfg.home / "sources").glob("*.jsonl")
    ):  # built by `kgirl-dual sources`
        kept = 0
        for line in src.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if isinstance(r, dict) and add(r, "harness"):
                    kept += 1
        from_harness -= kept
        from_sources[src.stem] = kept
    if teach_results is not None:
        if judge is None:
            log(
                "channel: teach results provided without a judge; skipping (untrusted verifier)"
            )
        else:
            for line in Path(teach_results).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                task = r.get("task") or r.get("prompt") or r.get("drill") or ""
                code = r.get("code") or r.get("solution") or r.get("winner_code") or ""
                if not task or not code:
                    continue
                try:
                    ok = _judge_verify(judge, str(task), str(code))
                except Exception as exc:
                    log(f"channel: judge verification failed: {exc}")
                    ok = False
                if ok:
                    add({"prompt": str(task), "completion": str(code)}, "drill")
                else:
                    judge_rejected += 1
    path = out_dir / "session_sft.jsonl"
    path.write_text(
        "\n".join(_row_text(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8"
    )
    report = {
        "ok": bool(rows),
        "path": str(path),
        "rows": len(rows),
        "from_harness": from_harness,
        "from_drills": from_drills,
        "from_sources": from_sources,
        "judge_rejected": judge_rejected,
    }
    if ledger is not None:
        ledger.record("channel_collected", report)
    return report


def _auto_export_chats(cfg: DualConfig, out_dir: Path, log: Callable) -> Path | None:
    """Export approved chat exchanges from a COPY of the live conversation store.

    The live DB belongs to the running daemon; ConversationStore runs migrations on open,
    so we never open it directly.
    """
    import os
    import shutil

    from kgirl.harness.mind.conversations import ConversationStore
    from kgirl.harness.mind.evolve import iter_chat_sft

    home = Path(os.environ.get("KGIRL_HOME", str(Path.home() / ".kgirl")))
    live = home / "conversations.db"
    if not live.is_file():
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    copy = out_dir / "conversations_copy.db"
    for suffix in ("", "-wal", "-shm"):
        src = live.with_name(live.name + suffix)
        if src.is_file():
            shutil.copy2(src, copy.with_name(copy.name + suffix))
    store = None
    try:
        store = ConversationStore(copy)
        out = out_dir / "chat_sft.jsonl"
        rows: list[dict] = []
        approved = filtered = 0
        for row in iter_chat_sft(store):
            approved += 1
            conv = store.get(row.get("conv"))
            scope = conv.scope if conv is not None else ""
            if _chat_scope_allowed(scope):
                rows.append(row)
            else:
                filtered += 1
        out.write_text(
            "\n".join(_row_text(row) for row in rows) + ("\n" if rows else ""),
            encoding="utf-8",
        )
        log(
            f"channel: auto-exported {len(rows)} of {approved} approved chat exchanges "
            f"from {live.name} (copy); filtered={filtered}"
        )
        return out if rows else None
    except Exception as exc:
        log(f"channel: chat auto-export failed: {exc}")
        return None
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()


def leak_screen(
    sft_path: str | Path,
    *,
    suite_seed: float = 0.4123,
    cfg: temper_gate.GateConfig | None = None,
) -> list[dict]:
    suite = {it.item: it.text for it in build_stage2_suite(suite_seed)}
    train = [doc.text for doc in iter_sft(sft_path)]
    return temper_gate.leaks(suite, train, cfg or temper_gate.GateConfig())
