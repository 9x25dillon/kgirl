"""Hybrid chunk retrieval: keyword and vector search, on the router when it answers.

The router holds the chunk index and the vector matrix. Each is reached through
one long-lived SSH pipe, so a query costs no new connection and no port is opened.
Every call has a deadline. A slow or dead router costs at most that deadline once,
then the local copies answer until the retry interval has passed.

Set these to turn it on (`KGIRL_ROUTER_SSH` is optional):

    KGIRL_CHUNKS_DB    local chunk index
    KGIRL_MATRIX       local vector matrix
    KGIRL_ROUTER_SSH   "ssh -i KEY ... root@192.168.1.1"
    KGIRL_ROUTER_DIR   directory on the router, default /mnt/kgirl

Without those two, `Retriever.from_env(home)` turns hybrid retrieval on by itself when
`<home>/chunks/all/all-repos.{db,kgvm}` exist. A caller that sets `KGIRL_CHUNKS_DB` (even to "") wins.
The router is never discovered: it needs `KGIRL_ROUTER_SSH`, which the launcher sets only when the carrier is up
and the router's copy is the current build.

`shared_chunks()` gives one in-RAM copy of the index per process, reloaded when the files are replaced.
"""

from __future__ import annotations

import json
import os
import select
import shlex
import sqlite3
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..util import fts_query, harness_home
from . import chunks as chunk_index
from .vectors import QUERY_PREFIX, Embedder, Matrix, ollama_embedder

MAGIC_READY = 0x5244474B
MAGIC_REQ = 0x5152474B
MAGIC_RESP = 0x5352474B
RRF_K = 60
SENTINEL = "__KGIRL_END__"


class RemoteError(Exception):
    pass


class Pipe:
    """A child process spoken to over stdin/stdout, with a deadline on every read."""

    def __init__(self, argv: list[str]):
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, bufsize=0)
        self.buf = b""
        self.closed = False

    def send(self, data: bytes) -> None:
        if self.closed:
            raise RemoteError("pipe closed")
        try:
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        except OSError as e:
            raise RemoteError(f"write failed: {e}") from e

    def _fill(self, deadline: float) -> None:
        if self.closed:
            raise RemoteError("pipe closed")
        left = deadline - time.monotonic()
        ready, _, _ = select.select([self.proc.stdout], [], [], max(left, 0))
        if not ready:
            raise RemoteError("deadline passed")
        data = os.read(self.proc.stdout.fileno(), 65536)
        if not data:
            raise RemoteError("pipe closed")
        self.buf += data

    def read_exact(self, n: int, deadline: float) -> bytes:
        while len(self.buf) < n:
            self._fill(deadline)
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def read_line(self, deadline: float) -> bytes:
        while b"\n" not in self.buf:
            self._fill(deadline)
        line, self.buf = self.buf.split(b"\n", 1)
        return line

    def close(self) -> None:
        self.closed = True
        for stream in (self.proc.stdin, self.proc.stdout):
            try:
                stream.close()
            except OSError:
                pass
        self.proc.kill()
        self.proc.wait()


class VectorPipe:
    """Client for kgvecd."""

    def __init__(self, argv: list[str], connect_timeout: float = 8.0):
        self.pipe = Pipe(argv)
        # One request and its response are one hold of this lock: the pipe is a single stream, so two threads
        # interleaving would read each other's replies.
        self._lock = threading.RLock()
        try:
            magic, self.count, self.dim = struct.unpack("<III", self.pipe.read_exact(
                12, time.monotonic() + connect_timeout))
        except RemoteError:
            self.close()
            raise
        if magic != MAGIC_READY:
            self.close()
            raise RemoteError("daemon sent a bad greeting")
        self.micros = 0

    def search(self, query_bits: bytes, query_vals: bytes, k: int, shortlist: int,
               timeout: float) -> list[tuple[int, int]]:
        with self._lock:
            deadline = time.monotonic() + timeout  # the deadline covers the exchange, not the wait for the lock
            self.pipe.send(struct.pack("<III", MAGIC_REQ, k, shortlist) + query_bits + query_vals)
            magic, n, self.micros = struct.unpack("<III", self.pipe.read_exact(12, deadline))
            if magic != MAGIC_RESP or n > k:
                raise RemoteError("daemon sent a bad response")
            body = self.pipe.read_exact(8 * n, deadline)
            return [struct.unpack_from("<Ii", body, 8 * i) for i in range(n)]

    def close(self) -> None:
        self.pipe.close()  # not under the lock: closing is what unblocks a stuck exchange


def sql_literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


class SqlPipe:
    """A long-lived read-only sqlite3 shell on the far side of a pipe."""

    def __init__(self, argv: list[str], connect_timeout: float = 8.0):
        self.pipe = Pipe(argv)
        self._lock = threading.RLock()  # request and response are one hold, as in VectorPipe
        try:
            self.query("SELECT 1 AS ok", connect_timeout)
        except RemoteError:
            self.close()
            raise

    def query(self, sql: str, timeout: float) -> list[dict]:
        with self._lock:
            deadline = time.monotonic() + timeout
            self.pipe.send(f"{sql};\nSELECT '{SENTINEL}' AS s;\n".encode())
            lines = []
            while True:
                line = self.pipe.read_line(deadline)
                if SENTINEL.encode() in line:
                    break
                lines.append(line)
        if not lines:
            return []
        try:
            return json.loads(b"\n".join(lines))
        except ValueError as e:
            raise RemoteError(f"bad JSON from sqlite3: {e}") from e

    def close(self) -> None:
        self.pipe.close()


@dataclass(frozen=True)
class ChunkHit:
    id: int
    repo: str
    path: str
    start_line: int
    end_line: int
    kind: str
    symbol: str
    text: str
    score: float

    def cite(self) -> str:
        return f"{self.repo}:{self.path}:{self.start_line}"


@dataclass
class RetrievalInfo:
    keyword_backend: str = ""
    vector_backend: str = ""
    millis: dict[str, float] = field(default_factory=dict)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


FETCH_COLUMNS = "id, repo, path, start_line, end_line, kind, symbol, text"
KEYWORD_SQL = ("SELECT rowid AS id FROM chunks_fts WHERE chunks_fts MATCH {query} ORDER BY "
               + chunk_index.BM25 + " LIMIT {limit}")
# With a repo the filter sits inside the search, so the LIMIT counts only that repo's hits.
KEYWORD_REPO_SQL = ("SELECT c.id AS id FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid"
                    " WHERE chunks_fts MATCH {query} AND c.repo = {repo} ORDER BY "
                    + chunk_index.BM25 + " LIMIT {limit}")
_UNSET = object()


def _stamp(path: Path) -> tuple[int, int, int]:
    st = os.stat(path)
    return (st.st_ino, st.st_mtime_ns, st.st_size)


class ChunkIndex:
    """The chunk database and the vector matrix, loaded for this process.

    With `memory` the database is copied into RAM (sqlite3 `backup()`); the matrix is always memory-mapped. The
    files' inode, mtime and size are remembered so `stale()` can tell that a rebuild replaced them.
    """

    def __init__(self, chunks_db: str | os.PathLike, matrix_path: str | os.PathLike, memory: bool = True):
        self.db_path, self.matrix_path = Path(chunks_db), Path(matrix_path)
        self.stamp = (_stamp(self.db_path), _stamp(self.matrix_path))  # before loading: a swap in between reloads
        self.lock = threading.RLock()
        src = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, check_same_thread=False)
        try:
            if memory:
                self.db = sqlite3.connect(":memory:", check_same_thread=False)
                src.backup(self.db)
                src.close()
            else:
                self.db = src
            row = self.db.execute("SELECT value FROM meta WHERE key = 'built_at'").fetchone()
            self.built_at = row[0] if row else None
            self.matrix = Matrix(self.matrix_path)
        except BaseException:
            for conn in {id(c): c for c in (src, getattr(self, "db", None)) if c is not None}.values():
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            raise
        self.memory = memory
        self._repo_ids: dict[str, np.ndarray] = {}

    def stale(self) -> bool:
        try:
            return (_stamp(self.db_path), _stamp(self.matrix_path)) != self.stamp
        except OSError:
            return True

    def keyword_ids(self, fts: str, limit: int, repo: str | None = None) -> list[int]:
        with self.lock:
            if repo:
                sql = KEYWORD_REPO_SQL.format(query="?", repo="?", limit=int(limit))
                return [r[0] for r in self.db.execute(sql, (fts, repo)).fetchall()]
            return [r[0] for r in self.db.execute(KEYWORD_SQL.format(query="?", limit=int(limit)), (fts,)).fetchall()]

    def repo_ids(self, repo: str) -> np.ndarray:
        """Ids of one repo's chunks, for restricting a vector search to it."""
        with self.lock:
            ids = self._repo_ids.get(repo)
            if ids is None:
                rows = self.db.execute("SELECT id FROM chunks WHERE repo = ?", (repo,)).fetchall()
                ids = self._repo_ids[repo] = np.asarray([r[0] for r in rows], dtype=np.int64)
            return ids

    def fetch(self, ids: list[int]) -> list[tuple]:
        marks = ",".join(str(int(i)) for i in ids)
        with self.lock:
            return self.db.execute(f"SELECT {FETCH_COLUMNS} FROM chunks WHERE id IN ({marks})").fetchall()

    def close(self) -> None:
        with self.lock:
            self.db.close()


_shared: dict[tuple[str, str], ChunkIndex] = {}
_shared_lock = threading.Lock()


def default_index_paths(home: str | os.PathLike | None = None) -> tuple[Path, Path]:
    d = (Path(home) if home else harness_home()) / "chunks" / "all"
    return d / "all-repos.db", d / "all-repos.kgvm"


def shared_chunks(path: Path | None = None, matrix: Path | None = None) -> ChunkIndex | None:
    """The one ChunkIndex of this process: the all-repos database as an in-memory copy plus its memory-mapped
    `.kgvm`. Asking again is two `stat` calls; when either file's inode or mtime has changed (a rebuild replaced
    it) a new index is loaded, so a long-running process picks up a rebuild without a restart. Objects handed out
    earlier stay valid for whoever still holds them. None when the files don't exist.

    `path` is the database (default `<KGIRL_HOME>/chunks/all/all-repos.db`); the matrix defaults to the same name
    with `.kgvm`."""
    db = Path(path) if path else default_index_paths()[0]
    mx = Path(matrix) if matrix else db.with_suffix(".kgvm")
    if not (db.is_file() and mx.is_file()):
        return None
    key = (str(db.resolve()), str(mx.resolve()))
    with _shared_lock:
        cur = _shared.get(key)
        if cur is not None and not cur.stale():
            return cur
        try:
            new = ChunkIndex(db, mx)
        except (sqlite3.Error, ValueError, OSError):
            if cur is not None:
                return cur  # a bad replacement doesn't take down what already works
            raise
        _shared[key] = new
        return new


class Retriever:
    def __init__(self, chunks_db: str | os.PathLike, matrix_path: str | os.PathLike, embed: Embedder | None = None,
                 vector_cmd: list[str] | None = None, sql_cmd: list[str] | None = None,
                 timeout: float = 0.5, retry_after: float = 30.0, shortlist: int = 400, candidates: int = 40,
                 shared: bool = False):
        """`shared` takes the process-wide in-RAM index (see `shared_chunks`) and follows its reloads; otherwise
        this retriever opens its own read-only copy of the files."""
        self._shared = shared
        self._paths = (Path(chunks_db), Path(matrix_path))
        self._index = (shared_chunks(*self._paths) if shared else None) or ChunkIndex(*self._paths, memory=False)
        self.embed = embed or ollama_embedder(self._index.matrix.model)
        self.vector_cmd, self.sql_cmd = vector_cmd, sql_cmd
        self.timeout, self.retry_after = timeout, retry_after
        self.shortlist, self.candidates = shortlist, candidates
        self._vec: VectorPipe | None = None
        self._sql: SqlPipe | None = None
        self._sql_build: object = _UNSET  # the build stamp the router's copy was last checked against
        self._state = threading.RLock()   # guards the two pipe slots and their retry clocks
        self._next_try = {"vec": 0.0, "sql": 0.0}
        self.info = RetrievalInfo()

    @property
    def index(self) -> ChunkIndex:
        if self._shared:
            fresh = shared_chunks(*self._paths)
            if fresh is not None:
                self._index = fresh
        return self._index

    @property
    def db(self) -> sqlite3.Connection:
        return self.index.db

    @property
    def matrix(self) -> Matrix:
        return self.index.matrix

    @property
    def built_at(self) -> str | None:
        return self.index.built_at

    @classmethod
    def from_env(cls, home: str | os.PathLike | None = None) -> "Retriever | None":
        """The retriever the environment asks for. With no `KGIRL_CHUNKS_DB` at all and a `home`, the index under
        `<home>/chunks/all/` is used when both files exist (the launcher's own rule, now in code). Anything the
        caller set wins, an empty value included, which turns retrieval off."""
        if "KGIRL_CHUNKS_DB" in os.environ or "KGIRL_MATRIX" in os.environ:
            chunks_db, matrix = os.environ.get("KGIRL_CHUNKS_DB"), os.environ.get("KGIRL_MATRIX")
        elif home is not None:
            db, mx = default_index_paths(home)
            chunks_db, matrix = (str(db), str(mx)) if db.is_file() and mx.is_file() else (None, None)
        else:
            return None
        if not chunks_db or not matrix:
            return None
        ssh = os.environ.get("KGIRL_ROUTER_SSH")
        vector_cmd = sql_cmd = None
        if ssh:
            base = shlex.split(ssh)
            where = os.environ.get("KGIRL_ROUTER_DIR", "/mnt/kgirl")
            vector_cmd = base + [f"{where}/kgvecd {where}/{Path(matrix).name}"]
            sql_cmd = base + [f"sqlite3 -batch -readonly -json {where}/{Path(chunks_db).name}"]
        return cls(chunks_db, matrix, vector_cmd=vector_cmd, sql_cmd=sql_cmd, shared=True)

    def _remote(self, name: str, make: Callable[[], object], attr: str):
        """The open pipe, a new one if it's time to try, or None while the router is out of favor."""
        with self._state:
            pipe = getattr(self, attr)
            if pipe is not None:
                return pipe
            if time.monotonic() < self._next_try[name]:
                return None
            try:
                pipe = make()
            except (OSError, RemoteError):
                self._next_try[name] = time.monotonic() + self.retry_after
                return None
            setattr(self, attr, pipe)
            return pipe

    def _drop(self, name: str, attr: str, only: object = None) -> None:
        """Close the pipe and wait before trying again. With `only`, act just when that pipe is still the current
        one: a thread that failed on a pipe another thread has already replaced must not close the new one."""
        with self._state:
            pipe = getattr(self, attr)
            if only is not None and pipe is not only:
                return
            if pipe is not None:
                pipe.close()
            setattr(self, attr, None)
            if name == "sql":
                self._sql_build = _UNSET
            self._next_try[name] = time.monotonic() + self.retry_after

    def _vector_pipe(self, index: ChunkIndex) -> VectorPipe | None:
        if not self.vector_cmd:
            return None
        pipe = self._remote("vec", lambda: VectorPipe(self.vector_cmd), "_vec")
        if pipe is not None and (pipe.count != index.matrix.count or pipe.dim != index.matrix.dim):
            self._drop("vec", "_vec", only=pipe)  # the router has a different build of the matrix
            return None
        return pipe

    def vector_ids(self, query: str, limit: int, repo: str | None = None,
                   index: ChunkIndex | None = None) -> list[int]:
        index = index or self.index
        t = time.perf_counter()
        vec = self.embed([QUERY_PREFIX + query])[0]
        self.info.millis["embed"] = (time.perf_counter() - t) * 1e3
        q_bits, q_vals = index.matrix.encode_query(vec)
        t = time.perf_counter()
        hits = None
        # The router's daemon ranks the whole matrix and knows no repos, so a repo-limited search runs here,
        # over only that repo's rows.
        pipe = None if repo else self._vector_pipe(index)
        if pipe is not None:
            try:
                hits = pipe.search(q_bits, q_vals, limit, self.shortlist, self.timeout)
                self.info.vector_backend = "router"
            except (OSError, RemoteError, struct.error):
                self._drop("vec", "_vec", only=pipe)
        if hits is None:
            allow = index.repo_ids(repo) if repo else None
            hits = index.matrix.search(q_bits, q_vals, limit, self.shortlist, allow=allow)
            self.info.vector_backend = "local"
        self.info.millis["vector"] = (time.perf_counter() - t) * 1e3
        return [h[0] for h in hits]

    def _sql_pipe(self, index: ChunkIndex) -> SqlPipe | None:
        if not self.sql_cmd:
            return None
        pipe = self._remote("sql", lambda: SqlPipe(self.sql_cmd), "_sql")
        if pipe is not None and self._sql_build != index.built_at:
            # Chunk ids only line up within one build, so a router copy from another build would mix its keyword
            # ids with the local vector ids. Compare build stamps once per connection and again whenever the
            # local index is reloaded, as `_vector_pipe` does for the matrix.
            try:
                rows = pipe.query("SELECT value FROM meta WHERE key = 'built_at'", self.timeout)
            except (OSError, RemoteError):
                rows = None
            if rows is None or (rows[0].get("value") if rows else None) != index.built_at:
                self._drop("sql", "_sql", only=pipe)
                return None
            self._sql_build = index.built_at
        return pipe

    def keyword_ids(self, query: str, limit: int, repo: str | None = None,
                    index: ChunkIndex | None = None) -> list[int]:
        index = index or self.index
        fts = fts_query(query)
        if not fts:
            return []
        t = time.perf_counter()
        pipe = self._sql_pipe(index)
        ids = None
        if pipe is not None:
            try:
                if repo:
                    sql = KEYWORD_REPO_SQL.format(query=sql_literal(fts), repo=sql_literal(repo), limit=int(limit))
                else:
                    sql = KEYWORD_SQL.format(query=sql_literal(fts), limit=int(limit))
                ids = [r["id"] for r in pipe.query(sql, self.timeout)]
                self.info.keyword_backend = "router"
            except (OSError, RemoteError, KeyError, TypeError):
                self._drop("sql", "_sql", only=pipe)
        if ids is None:
            ids = index.keyword_ids(fts, limit, repo)
            self.info.keyword_backend = "local"
        self.info.millis["keyword"] = (time.perf_counter() - t) * 1e3
        return ids

    def fetch(self, ids: list[int], index: ChunkIndex | None = None) -> dict[int, tuple]:
        if not ids:
            return {}
        index = index or self.index
        marks = ",".join(str(int(i)) for i in ids)
        t = time.perf_counter()
        rows = None
        pipe = self._sql_pipe(index)
        if pipe is not None:
            try:
                got = pipe.query(f"SELECT {FETCH_COLUMNS} FROM chunks WHERE id IN ({marks})", self.timeout * 4)
                rows = [tuple(r[c] for c in FETCH_COLUMNS.split(", ")) for r in got]
            except (OSError, RemoteError, KeyError, TypeError):
                self._drop("sql", "_sql", only=pipe)
        if rows is None:
            rows = index.fetch(ids)
        self.info.millis["fetch"] = (time.perf_counter() - t) * 1e3
        return {r[0]: r for r in rows}

    def search(self, query: str, limit: int = 8, repo: str | None = None) -> list[ChunkHit]:
        """Best chunks for `query`, from `repo` only when one is named: the repo limits both searches before
        fusion, so a repo whose chunks all rank below other repos' still gets its own top hits. A failed embedder
        leaves keyword search; it never raises for that."""
        self.info = RetrievalInfo()
        index = self.index  # one index for the whole search, even if a rebuild is picked up meanwhile
        keyword = self.keyword_ids(query, self.candidates, repo, index)
        try:
            vector = self.vector_ids(query, self.candidates, repo, index)
        except (OSError, ValueError, KeyError) as e:  # Ollama down or the wrong model
            self.info.vector_backend = f"unavailable: {type(e).__name__}"
            vector = []
        fused = reciprocal_rank_fusion([keyword, vector])[:limit]
        rows = self.fetch([i for i, _ in fused], index)
        return [ChunkHit(*rows[i], score=s) for i, s in fused if i in rows]

    def close(self) -> None:
        for name, attr in (("vec", "_vec"), ("sql", "_sql")):
            self._drop(name, attr)
        if not self._shared:  # the shared index belongs to the process, not to one retriever
            self._index.close()
