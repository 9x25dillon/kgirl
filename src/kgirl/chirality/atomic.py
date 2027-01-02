"""Scoped non-abortable section; this is not a host security boundary (L0 scope note)."""

from __future__ import annotations

import signal
import threading
from contextlib import contextmanager
from typing import Any, Iterator


@contextmanager
def atomic_irreversible_section(ledger: Any, transition_id: str) -> Iterator[None]:
    """Block ordinary in-process cancellation and record exceptions instead of propagating them.

    In scope: Python exceptions and SIGINT/SIGTERM/SIGQUIT on platforms exposing
    ``pthread_sigmask``.  SIGKILL, OOM-kill, power loss, and host death are out
    of scope.  The caller's ``in_flight`` ledger row is the recovery evidence for
    those cases; an orphaned row must fail closed (L0 scope statement).
    """

    blocked = {signal.SIGINT, signal.SIGTERM, signal.SIGQUIT}
    old_mask = None
    old_handlers: dict[signal.Signals, Any] = {}

    def swallow(_signum: int, _frame: Any) -> None:
        return None

    try:
        if (
            hasattr(signal, "pthread_sigmask")
            and threading.current_thread() is threading.main_thread()
        ):
            for signum in blocked:
                old_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, swallow)
            old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
        try:
            yield
        except BaseException as exc:
            ledger.record_exception(transition_id, exc)
    finally:
        if old_mask is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)
