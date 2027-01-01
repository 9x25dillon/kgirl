"""A small process pool for CPU-bound work, kept off the GPU lane and out of the UI thread.

    cpu_workers()   how many worker processes (KGIRL_CPU_WORKERS; default cores - 4, at least 1; 0 = none)
    cpu_map(fn, items)   like `[fn(x) for x in items]`, order kept, spread over the pool
    shutdown()      stop the pool (also runs at exit)

`cpu_map` quietly does the work in this process when a pool cannot help: workers is 0, there is at most one
item, `fn` or an item does not pickle (a lambda, a closure), or the pool died. An exception raised by `fn`
itself is never swallowed: it comes back to the caller as it would from a plain loop.

Workers are started with "spawn", not "fork": this process runs threads, SQLite handles and numpy, none of
which survive a fork safely.
"""

from __future__ import annotations

import atexit
import multiprocessing
import os
import pickle
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

_lock = threading.Lock()
_pool: ProcessPoolExecutor | None = None
_pool_size = 0


def cpu_workers() -> int:
    raw = os.environ.get("KGIRL_CPU_WORKERS", "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass  # a typo in the env var should not turn the pool off or crash a caller
    return max(1, (os.cpu_count() or 1) - 4)


def _picklable(fn: object, items: list) -> bool:
    try:
        pickle.dumps(fn)
        for item in items:
            pickle.dumps(item)
    except Exception:  # PicklingError, AttributeError ("local object"), TypeError ("cannot pickle ...")
        return False
    return True


def _get_pool(workers: int) -> ProcessPoolExecutor:
    global _pool, _pool_size
    with _lock:
        if _pool is not None and _pool_size != workers:
            _pool.shutdown(wait=False, cancel_futures=True)
            _pool = None
        if _pool is None:
            _pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
            _pool_size = workers
        return _pool


def _drop_pool() -> None:
    global _pool, _pool_size
    with _lock:
        pool, _pool, _pool_size = _pool, None, 0
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def cpu_map(fn: Callable[[T], R], items: Iterable[T], *, chunksize: int = 1) -> list[R]:
    work = list(items)
    workers = cpu_workers()
    if workers <= 0 or len(work) <= 1 or not _picklable(fn, work):
        return [fn(x) for x in work]
    try:
        return list(_get_pool(workers).map(fn, work, chunksize=max(1, chunksize)))
    except BrokenProcessPool:  # a worker was killed (out of memory, say): redo the batch here
        _drop_pool()
        return [fn(x) for x in work]


def shutdown() -> None:
    global _pool, _pool_size
    with _lock:
        pool, _pool, _pool_size = _pool, None, 0
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)


atexit.register(shutdown)
