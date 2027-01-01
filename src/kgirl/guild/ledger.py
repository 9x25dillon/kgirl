from __future__ import annotations
import sqlite3
import time
from pathlib import Path

from .contracts import incumbent_fallback


class GuildLedger:
    """Append-first prediction ledger with fail-closed incumbent fallback."""

    def __init__(self, home: str | Path):
        root = Path(home).expanduser() / "guild"
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "guild.db"
        self.db = None
        self.degraded = False
        self.degraded_reason = ""
        try:
            db = sqlite3.connect(self.path)
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS predictions(
              id INTEGER PRIMARY KEY, sid TEXT NOT NULL, expert_id TEXT NOT NULL, lane TEXT NOT NULL,
              seq INTEGER NOT NULL, predicted_at REAL NOT NULL, prediction REAL NOT NULL,
              outcome REAL, label_seq INTEGER, grade TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS sessions(
              sid TEXT PRIMARY KEY, workspace_fp TEXT NOT NULL, created_at REAL NOT NULL, last_seen REAL NOT NULL)""")
            db.commit()
            self.db = db
        except (sqlite3.DatabaseError, OSError) as exc:
            self.degraded = True
            self.degraded_reason = f"{type(exc).__name__}: {exc}"

    def resolve(self, *_args, **_kwargs) -> dict:
        if self.degraded:
            return incumbent_fallback("ledger_corrupt")
        return {"incumbent": "kgirl-agent-b0", "abstain": False, "reason": "ledger_ready"}

    def _require_db(self):
        if self.db is None:
            raise RuntimeError("guild ledger unavailable; incumbent fallback is required")

    def register_session(self, sid: str, workspace_fp: str) -> None:
        self._require_db()
        now = time.time()
        self.db.execute("INSERT OR REPLACE INTO sessions VALUES(?,?,?,?)",
                        (sid, workspace_fp, now, now))
        self.db.commit()

    def record_prediction(self, sid: str, expert_id: str, lane: str, seq: int, prediction: float,
                          predicted_at: float | None = None) -> int:
        self._require_db()
        if int(seq) < 0:
            raise ValueError("sequence must be non-negative")
        ts = time.time() if predicted_at is None else float(predicted_at)
        cur = self.db.execute(
            "INSERT INTO predictions(sid,expert_id,lane,seq,predicted_at,prediction) VALUES(?,?,?,?,?,?)",
            (sid, expert_id, lane, int(seq), ts, float(prediction)))
        self.db.commit()
        return int(cur.lastrowid)

    def label(self, prediction_id: int, outcome: float, label_seq: int, labeled_at: float | None = None) -> None:
        self._require_db()
        row = self.db.execute("SELECT seq,predicted_at,outcome FROM predictions WHERE id=?",
                              (prediction_id,)).fetchone()
        if row is None:
            raise KeyError(prediction_id)
        if row[2] is not None:
            raise ValueError("prediction already labeled")
        if int(label_seq) <= int(row[0]):
            raise ValueError("labels must follow predictions")
        if labeled_at is not None and float(labeled_at) < float(row[1]):
            raise ValueError("label timestamp precedes prediction")
        self.db.execute("UPDATE predictions SET outcome=?, label_seq=? WHERE id=?",
                        (float(outcome), int(label_seq), prediction_id))
        self.db.commit()

    def close(self) -> None:
        if self.db is not None:
            self.db.close()
