from __future__ import annotations
import sqlite3
from pathlib import Path


class CorroborationLedger:
    """Bound session e-process lineages within each definition and group."""

    def __init__(self, home: str | Path, max_lineages: int = 3):
        root = Path(home).expanduser() / "guild"
        root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "guild.db")
        self.max_lineages = int(max_lineages)
        self.db.execute("""CREATE TABLE IF NOT EXISTS corroboration(
          definition TEXT NOT NULL, group_id TEXT NOT NULL, lineage TEXT NOT NULL,
          PRIMARY KEY(definition, group_id, lineage))""")
        self.db.commit()

    def admit(self, definition: str, group_id: str, lineage: str) -> bool:
        row = self.db.execute(
            "SELECT 1 FROM corroboration WHERE definition=? AND group_id=? AND lineage=?",
            (definition, group_id, lineage),
        ).fetchone()
        if row is not None:
            return True
        count = self.db.execute(
            "SELECT COUNT(*) FROM corroboration WHERE definition=? AND group_id=?",
            (definition, group_id),
        ).fetchone()[0]
        if int(count) >= self.max_lineages:
            return False
        self.db.execute(
            "INSERT INTO corroboration(definition,group_id,lineage) VALUES(?,?,?)",
            (definition, group_id, lineage),
        )
        self.db.commit()
        return True

    def close(self) -> None:
        self.db.close()
