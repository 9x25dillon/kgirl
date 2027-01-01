"""Soup: one shared memory pool every agent reads from and feeds back into.

A Fragment is a small, self-contained unit of knowledge:

    fact         "numbskull_dual_orchestrator is imported by 8 kgirl files"
    abstraction  "to add an Ollama backend, implement Backend.available/complete"
    trajectory   a compressed accepted agent run (goal, op sequence, diff, verdict)
    preference   "user wants Claude for summaries, local models for code"
    antipattern  "editing tests to make them pass was rejected"
    note         anything else
    skill        a forged, named routine (skills.py)
    episode      the rolling summary of one conversation (mind/reflect.py)
    exemplar     a spec, its accepted code and the tests that agreed on it (mind/builder.py)

Recall is *just-in-time*: at task arrival, fragments are ranked by
relevance x utility x recency and packed greedily into a token budget with a
near-duplicate filter. Nothing is recalled that does not fit.

Utility is a Beta(1,1)-prior posterior over outcomes of tasks the fragment was
recalled into (credit assignment). That makes memory *task adaptive* without
touching model weights: fragments that help get recalled more; fragments that
co-occur with failures sink. (Confidence: Level 0 mechanism — bandit-style
credit assignment; whether it improves a given local model is Level 2 and is
what `soup stats` + the ledger let you measure.)
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from ..util import estimate_tokens, fts_query, harness_home, jaccard, now, search_terms, sha1, shingles

KINDS = ("fact", "abstraction", "trajectory", "preference", "antipattern", "note", "skill", "episode",
         "exemplar")
STATUSES = ("staged", "active", "retired")

SCHEMA = """
CREATE TABLE IF NOT EXISTS fragments (
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL, tags TEXT DEFAULT '',
  source TEXT DEFAULT '', scope TEXT DEFAULT '*', status TEXT NOT NULL DEFAULT 'active',
  support INTEGER DEFAULT 1, wins REAL DEFAULT 0, losses REAL DEFAULT 0, uses INTEGER DEFAULT 0,
  created REAL, last_used REAL, hash TEXT UNIQUE, data TEXT, last_credited REAL);
CREATE INDEX IF NOT EXISTS ix_frag_status ON fragments(status, kind);
CREATE VIRTUAL TABLE IF NOT EXISTS frag_fts USING fts5(terms, text, tags, tokenize='unicode61 remove_diacritics 2');
CREATE TABLE IF NOT EXISTS ledger (
  seq INTEGER PRIMARY KEY, ts REAL, op TEXT, fragment_id INTEGER, before TEXT, after TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS frag_vectors (
  fid INTEGER PRIMARY KEY, dim INTEGER NOT NULL, vec BLOB NOT NULL);
"""

# (table, column, declaration): added to a database made before the column existed
MIGRATIONS = (
    ("fragments", "last_credited", "REAL"),   # when the fragment last took part in a scored outcome
)

RRF_K = 60             # reciprocal-rank-fusion constant; keyword and vector lists get equal weight
VECTOR_FLOOR = 0.30    # cosine below this is not a vector hit, so "nearest of nothing" adds no noise
EMBED_COOLDOWN = 60.0  # seconds a failing embedder is left alone before the next write tries it again

Embedder = Callable[[Sequence[str]], "np.ndarray"]


@dataclass(frozen=True)
class Fragment:
    id: int
    kind: str
    text: str
    tags: str
    source: str
    scope: str
    status: str
    support: int
    wins: float
    losses: float
    uses: int
    created: float
    last_used: float | None
    data: str | None = None
    last_credited: float | None = None

    @property
    def evidence(self) -> float:
        return self.wins + self.losses

    @property
    def utility(self) -> float:
        return (self.wins + 1.0) / (self.evidence + 2.0)

    def bound(self, z: float) -> float:
        """Normal-approx bound on utility; z<0 lower, z>0 upper."""
        n = self.evidence + 2.0
        m = self.utility
        return min(1.0, max(0.0, m + z * math.sqrt(m * (1 - m) / n)))

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)

    def render(self) -> str:
        tag = f" [{self.tags}]" if self.tags else ""
        return f"({self.kind}#{self.id} u={self.utility:.2f}){tag} {self.text}"


@dataclass(frozen=True)
class Recall:
    query: str
    fragments: tuple[Fragment, ...]
    tokens: int
    budget: int

    @property
    def ids(self) -> list[int]:
        return [f.id for f in self.fragments]

    def render(self) -> str:
        return "\n".join(f"- {f.render()}" for f in self.fragments)


class _Rows:
    """A statement's result, fetched in full while the lock was held: rows, `fetchone`, `fetchall`, `lastrowid`."""

    __slots__ = ("rows", "lastrowid", "rowcount")

    def __init__(self, rows: list, lastrowid: int | None, rowcount: int):
        self.rows, self.lastrowid, self.rowcount = rows, lastrowid, rowcount

    def __iter__(self):
        return iter(self.rows)

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self) -> list:
        return list(self.rows)


class _LockedDB:
    """The pool's one SQLite connection, shared by the UI, console jobs and reflection threads. Every statement
    runs under the pool's lock and its rows are read before the lock is let go, so a reader never steps into
    another thread's statement or open transaction. Writes keep using `with self._lock, self.db:` for their
    transaction; the lock is re-entrant. (Same pattern as mind/conversations.py.)"""

    def __init__(self, conn: sqlite3.Connection, lock):
        self._conn, self._lock = conn, lock

    def execute(self, sql: str, args=()) -> _Rows:
        with self._lock:
            cur = self._conn.execute(sql, args)
            return _Rows(cur.fetchall(), cur.lastrowid, cur.rowcount)

    def executemany(self, sql: str, seq) -> _Rows:
        with self._lock:
            cur = self._conn.executemany(sql, seq)
            return _Rows([], cur.lastrowid, cur.rowcount)

    def executescript(self, script: str) -> None:
        with self._lock:
            self._conn.executescript(script)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @property
    def row_factory(self):
        return self._conn.row_factory

    @row_factory.setter
    def row_factory(self, value) -> None:
        self._conn.row_factory = value

    def __enter__(self):
        self._lock.acquire()
        try:
            return self._conn.__enter__()
        except BaseException:
            self._lock.release()
            raise

    def __exit__(self, *exc):
        try:
            return self._conn.__exit__(*exc)
        finally:
            self._lock.release()


class Soup:
    def __init__(self, db_path: str | os.PathLike | None = None, half_life_days: float = 30.0,
                 embed: "Embedder | None" = None):
        path = Path(db_path) if db_path else harness_home() / "soup.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.half_life = half_life_days * 86400.0
        self._lock = threading.RLock()
        self.db = _LockedDB(sqlite3.connect(str(path), check_same_thread=False), self._lock)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)
        for table, col, decl in MIGRATIONS:       # a database made before this column existed
            if col not in {r["name"] for r in self.db.execute(f"PRAGMA table_info({table})")}:
                with self.db:
                    self.db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
        # Optional embedder (text batch -> float matrix). Off by default: a Soup never reaches for a model on
        # its own. With one set, each new fragment gets a vector on write and `recall` fuses vector hits in.
        self.embed = embed
        self._embed_down_until = 0.0

    def close(self) -> None:
        self.db.close()

    # ------------------------------------------------------------------ writes

    def add(self, text: str, kind: str = "note", tags: str | list[str] = "", source: str = "", scope: str = "*",
            status: str = "active", data: str | None = None) -> int:
        """Insert a fragment; an exact duplicate reinforces the existing one instead."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}")
        text = " ".join(text.split()) if kind not in ("trajectory", "exemplar") else text.strip()
        if not text:
            raise ValueError("empty fragment")
        tags = ",".join(tags) if isinstance(tags, (list, tuple)) else tags
        h = sha1(f"{kind}\x00{scope}\x00{text}")
        with self._lock, self.db:
            row = self.db.execute("SELECT id, status FROM fragments WHERE hash=?", (h,)).fetchone()
            if row and row["status"] != "retired":
                self.db.execute("UPDATE fragments SET support = support + 1 WHERE id=?", (row["id"],))
                self._log("reinforce", row["id"], detail=source)
                return row["id"]
            if row:
                # the same text came back after it was retired: bring the row back (at the status the caller asked
                # for, so a staged resubmission is reviewed again) instead of dropping the new fragment
                fid = row["id"]
                self.db.execute("UPDATE fragments SET support = support + 1, status = ? WHERE id=?", (status, fid))
                self._log("reactivate", fid, before="retired", after=status, detail=f"{kind} {source}")
            else:
                fid = self.db.execute(
                    "INSERT INTO fragments(kind, text, tags, source, scope, status, created, hash, data)"
                    " VALUES (?,?,?,?,?,?,?,?,?)", (kind, text, tags, source, scope, status, now(), h, data)).lastrowid
                self.db.execute("INSERT INTO frag_fts(rowid, terms, text, tags) VALUES (?,?,?,?)",
                                (fid, search_terms(text, tags), text, tags))
                self._log("add", fid, after=status, detail=f"{kind} {source}")
        self._embed_fragment(fid, text)   # outside the transaction: an embedder may be slow, and may fail
        return fid

    def credit(self, ids: list[int], success: bool, weight: float = 1.0) -> None:
        if not ids:
            return
        col = "wins" if success else "losses"
        with self._lock, self.db:
            t = now()
            self.db.executemany(f"UPDATE fragments SET {col} = {col} + ?, last_credited = ? WHERE id=?",
                                [(weight, t, i) for i in ids])
            self._log("credit", None, detail=f"{col}+{weight} -> {ids[:20]}")

    def reinforce(self, fid: int, detail: str = "") -> None:
        with self._lock, self.db:
            self.db.execute("UPDATE fragments SET support = support + 1 WHERE id=?", (fid,))
            self._log("reinforce", fid, detail=detail)

    def update_data(self, fid: int, data: str, support: int | None = None, detail: str = "") -> None:
        """Replace a fragment's `data` (and optionally set its support): for a record that is revised in place, like
        a forged skill whose evidence grew. Status, text and credit are left alone."""
        with self._lock, self.db:
            if support is None:
                self.db.execute("UPDATE fragments SET data=? WHERE id=?", (data, fid))
            else:
                self.db.execute("UPDATE fragments SET data=?, support=? WHERE id=?", (data, int(support), fid))
            self._log("update", fid, detail=detail)

    def set_status(self, fid: int, status: str, reason: str = "") -> None:
        if status not in STATUSES:
            raise ValueError(status)
        with self._lock, self.db:
            row = self.db.execute(
                "SELECT status, support, wins, losses FROM fragments WHERE id=?", (fid,)
            ).fetchone()
            if not row or row["status"] == status:
                return
            self.db.execute("UPDATE fragments SET status=? WHERE id=?", (status, fid))
            snapshot = {"reason": reason[:350], "support": row["support"],
                        "wins": row["wins"], "losses": row["losses"]}
            self._log("status", fid, before=row["status"], after=status,
                      detail=json.dumps(snapshot, sort_keys=True))

    def decay(self, gamma: float) -> None:
        """Shrink active evidence toward the prior (regularization: old wins must be re-earned). Staged rows are
        left alone: they have had no chance to be recalled, so their only evidence (the run that proposed them)
        must not fade before the review gate sees it."""
        with self._lock, self.db:
            self.db.execute("UPDATE fragments SET wins = wins * ?, losses = losses * ? WHERE status = 'active'",
                            (gamma, gamma))
            self._log("decay", None, detail=f"gamma={gamma}")

    def _log(self, op: str, fid: int | None, before: str = "", after: str = "", detail: str = "") -> None:
        self.db.execute("INSERT INTO ledger(ts, op, fragment_id, before, after, detail) VALUES (?,?,?,?,?,?)",
                        (now(), op, fid, before, after, detail[:500]))

    # ------------------------------------------------------------------ vectors

    def use_ollama_embedder(self, model: str | None = None, url: str | None = None) -> None:
        """Embed with the one harness embedder (atlas.vectors.ollama_embedder, on the CPU so the GPU stays free)."""
        from ..atlas.vectors import DEFAULT_MODEL, ollama_embedder
        self.embed = ollama_embedder(model or DEFAULT_MODEL, url=url, cpu=True)

    def _embed_texts(self, embed, texts: list[str], query: bool = False):
        import numpy as np
        from ..atlas.vectors import DOC_PREFIX, QUERY_PREFIX, normalize
        prefix = QUERY_PREFIX if query else DOC_PREFIX
        m = np.asarray(embed([prefix + t for t in texts]), dtype=np.float32)
        if m.ndim != 2 or m.shape[0] != len(texts):
            raise ValueError("embedder must return one vector per text")
        return normalize(m)

    def _store_vectors(self, ids: list[int], mat) -> None:
        with self._lock, self.db:
            self.db.executemany("INSERT OR REPLACE INTO frag_vectors(fid, dim, vec) VALUES (?,?,?)",
                                [(i, int(mat.shape[1]), mat[k].astype("float32").tobytes()) for k, i in enumerate(ids)])

    def _embed_fragment(self, fid: int, text: str) -> None:
        """Make the vector for a fragment on write. Never raises: an embedder that is down must not lose a memory
        (the fragment is simply unembedded until `backfill_vectors`)."""
        embed = self.embed
        if embed is None or now() < self._embed_down_until:
            return
        if self.db.execute("SELECT 1 FROM frag_vectors WHERE fid=?", (fid,)).fetchone():
            return
        try:
            self._store_vectors([fid], self._embed_texts(embed, [text]))
        except Exception:
            self._embed_down_until = now() + EMBED_COOLDOWN

    def backfill_vectors(self, embed: "Embedder | None" = None, batch: int = 64) -> int:
        """Give every non-retired fragment that lacks a vector one; returns how many were written. Raises if the
        embedder fails (this is the explicit command, not a write path)."""
        embed = embed or self.embed
        if embed is None:
            raise ValueError("no embedder: pass one, or call use_ollama_embedder()")
        todo = [(r["id"], r["text"]) for r in self.db.execute(
            "SELECT f.id, f.text FROM fragments f LEFT JOIN frag_vectors v ON v.fid = f.id"
            " WHERE v.fid IS NULL AND f.status != 'retired' ORDER BY f.id")]
        n = 0
        for i in range(0, len(todo), max(1, batch)):
            chunk = todo[i:i + max(1, batch)]
            self._store_vectors([c[0] for c in chunk], self._embed_texts(embed, [c[1] for c in chunk]))
            n += len(chunk)
        return n

    def vectors(self, ids: list[int]) -> dict[int, "np.ndarray"]:
        """Stored unit vectors for the given fragment ids (those that have one)."""
        import numpy as np
        out: dict[int, np.ndarray] = {}
        for i in range(0, len(ids), 500):
            part = ids[i:i + 500]
            for r in self.db.execute(f"SELECT fid, vec FROM frag_vectors WHERE fid IN ({','.join('?' * len(part))})",
                                     part):
                out[r["fid"]] = np.frombuffer(r["vec"], dtype=np.float32)
        return out

    def vector_count(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) AS n FROM frag_vectors").fetchone()["n"])

    def _vector_hits(self, query: str, where: str, args: list, limit: int) -> list[tuple[int, float]]:
        """(id, cosine) of the fragments nearest the query, best first; empty without an embedder or vectors."""
        embed = self.embed
        if embed is None or now() < self._embed_down_until:
            return []
        rows = self.db.execute(f"SELECT v.fid AS fid, v.dim AS dim, v.vec AS vec FROM frag_vectors v"
                               f" JOIN fragments f ON f.id = v.fid WHERE {where}", args).fetchall()
        if not rows:
            return []
        import numpy as np
        try:
            q = self._embed_texts(embed, [query], query=True)[0]
        except Exception:
            self._embed_down_until = now() + EMBED_COOLDOWN
            return []
        rows = [r for r in rows if r["dim"] == q.shape[0]]
        if not rows:
            return []
        mat = np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows])
        sims = mat @ q
        order = sorted(range(len(rows)), key=lambda i: (-float(sims[i]), rows[i]["fid"]))
        return [(rows[i]["fid"], float(sims[i])) for i in order[:limit] if sims[i] >= VECTOR_FLOOR]

    # ------------------------------------------------------------------ reads

    def get(self, fid: int) -> Fragment | None:
        row = self.db.execute("SELECT * FROM fragments WHERE id=?", (fid,)).fetchone()
        return _frag(row) if row else None

    def all(self, status: str | None = None, kind: str | None = None) -> list[Fragment]:
        sql, args = "SELECT * FROM fragments WHERE 1=1", []
        if status:
            sql, args = sql + " AND status=?", args + [status]
        if kind:
            sql, args = sql + " AND kind=?", args + [kind]
        return [_frag(r) for r in self.db.execute(sql + " ORDER BY id", args)]

    def similar(self, text: str, kind: str | None = None, limit: int = 10) -> list[tuple[Fragment, float]]:
        q = fts_query(text, max_terms=16)
        if not q:
            return []
        sql = ("SELECT f.* FROM frag_fts JOIN fragments f ON f.id = frag_fts.rowid WHERE frag_fts MATCH ?"
               + (" AND f.kind=?" if kind else "") + " AND f.status != 'retired' ORDER BY bm25(frag_fts) LIMIT ?")
        rows = self.db.execute(sql, (q, kind, limit) if kind else (q, limit)).fetchall()
        sh = shingles(text, 2)
        return sorted(((_frag(r), jaccard(sh, shingles(r["text"], 2))) for r in rows), key=lambda t: -t[1])

    def recall(self, query: str, budget_tokens: int = 600, kinds: tuple[str, ...] | None = None,
               scope: str | None = None, statuses: tuple[str, ...] = ("active",), exclude: tuple[int, ...] = (),
               candidates: int = 40, diversity: float = 0.6, offset: int = 0, fallback: bool = True) -> Recall:
        """Just-in-time recall under a hard token budget.

        `offset` rotates the candidate list so parallel agents can be given
        different (diverse) memory slices of the same pool.

        `fallback=False` returns only fragments that match the query's words. The default also fills a
        sparse result with the most useful fragments in scope, which suits a task that always wants its
        best lessons and does not suit a conversation, where unrelated memory is noise (and would then
        be credited or blamed for an answer it had nothing to do with).
        """
        clauses = [f"f.status IN ({','.join('?' * len(statuses))})"]
        args: list = list(statuses)
        if kinds:
            clauses.append(f"f.kind IN ({','.join('?' * len(kinds))})")
            args.extend(kinds)
        if scope:
            clauses.append("f.scope IN ('*', ?)")
            args.append(scope)
        where = " AND ".join(clauses)
        q = fts_query(query, max_terms=16)
        kw: list = []
        if q:
            kw = self.db.execute(
                f"SELECT f.*, bm25(frag_fts) AS rank FROM frag_fts JOIN fragments f ON f.id=frag_fts.rowid"
                f" WHERE frag_fts MATCH ? AND {where} ORDER BY rank LIMIT ?", [q, *args, candidates]).fetchall()
        vec = self._vector_hits(query, where, args, candidates)
        rows: list[tuple[sqlite3.Row, float]] = []
        if vec:
            # hybrid: keyword and vector rankings fused with equal-weight reciprocal rank fusion. The vector list is
            # NOT down-weighted (that failed its bar); the cosine floor is what keeps it from adding noise.
            fused: dict[int, float] = {}
            for rank, r in enumerate(kw, 1):
                fused[r["id"]] = fused.get(r["id"], 0.0) + 1.0 / (RRF_K + rank)
            for rank, (fid, _) in enumerate(vec, 1):
                fused[fid] = fused.get(fid, 0.0) + 1.0 / (RRF_K + rank)
            have = {r["id"]: r for r in kw}
            missing = [i for i in fused if i not in have]
            if missing:
                for r in self.db.execute(
                        f"SELECT f.* FROM fragments f WHERE f.id IN ({','.join('?' * len(missing))})", missing):
                    have[r["id"]] = r
            for fid, sc in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:candidates]:
                rows.append((have[fid], sc))
        else:
            rows = [(r, -float(r["rank"])) for r in kw]
        if fallback and len(rows) < 3:  # sparse query: fall back to the most useful fragments in scope
            seen = {r["id"] for r, _ in rows}
            for r in self.db.execute(
                    f"SELECT f.* FROM fragments f WHERE {where} ORDER BY (f.wins+1.0)/(f.wins+f.losses+2.0) DESC,"
                    f" f.support DESC LIMIT ?", [*args, candidates]):
                if r["id"] not in seen:
                    rows.append((r, 0.0))
        if not rows:
            return Recall(query, (), 0, budget_tokens)
        top = max(s for _, s in rows) or 1.0
        t = now()
        scored: list[tuple[float, Fragment]] = []
        for r, s in rows:
            f = _frag(r)
            if f.id in exclude:
                continue
            rel = 0.25 + 0.75 * (s / top if top > 0 else 0.0)
            age = t - (f.last_used or f.created or t)
            recency = 0.5 ** (age / self.half_life) if self.half_life > 0 else 1.0
            support = 1.0 + 0.1 * math.log1p(f.support)
            scored.append((rel * (0.35 + 0.65 * f.utility) * (0.5 + 0.5 * recency) * support, f))
        scored.sort(key=lambda x: (-x[0], x[1].id))
        if offset and scored:
            k = offset % len(scored)
            scored = scored[k:] + scored[:k]
        picked: list[Fragment] = []
        picked_sh: list[set[str]] = []
        used = 0
        for _, f in scored:
            if used + f.tokens > budget_tokens:
                continue
            sh = shingles(f.text, 2)
            if any(jaccard(sh, p) >= diversity for p in picked_sh):
                continue
            picked.append(f)
            picked_sh.append(sh)
            used += f.tokens
        if picked:
            with self._lock, self.db:
                self.db.executemany("UPDATE fragments SET uses = uses + 1, last_used = ? WHERE id=?",
                                    [(t, f.id) for f in picked])
        return Recall(query, tuple(picked), used, budget_tokens)

    def stats(self) -> dict:
        rows = self.db.execute("SELECT status, kind, COUNT(*) AS n, AVG((wins+1.0)/(wins+losses+2.0)) AS u"
                               " FROM fragments GROUP BY status, kind ORDER BY status, kind").fetchall()
        return {f"{r['status']}/{r['kind']}": {"n": r["n"], "mean_utility": round(r["u"], 3)} for r in rows}

    def ledger(self, since: float = 0.0, limit: int = 200) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM ledger WHERE ts >= ? ORDER BY seq DESC LIMIT ?",
                               (since, limit)).fetchall()


def _frag(r: sqlite3.Row) -> Fragment:
    return Fragment(r["id"], r["kind"], r["text"], r["tags"] or "", r["source"] or "", r["scope"] or "*",
                    r["status"], r["support"], r["wins"], r["losses"], r["uses"], r["created"], r["last_used"],
                    r["data"], r["last_credited"])
