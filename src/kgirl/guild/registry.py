from __future__ import annotations
import json, sqlite3, time
from pathlib import Path
from .contracts import ExpertManifest, STAGES

_NEXT = {a: b for a, b in zip(STAGES, STAGES[1:])}

class Registry:
    def __init__(self, home: str | Path):
        root = Path(home).expanduser() / "guild"
        root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "guild.db")
        self.db.execute("""CREATE TABLE IF NOT EXISTS experts(
          expert_id TEXT PRIMARY KEY, manifest TEXT NOT NULL, stage TEXT NOT NULL,
          lease TEXT, updated REAL NOT NULL)""")
        self.db.commit()

    def put(self, manifest: ExpertManifest) -> None:
        self.db.execute("INSERT OR REPLACE INTO experts VALUES(?,?,?,?,?)",
                        (manifest.expert_id, json.dumps(manifest.signed_dict(), sort_keys=True),
                         manifest.stage, None, time.time()))
        self.db.commit()

    def get(self, expert_id: str) -> ExpertManifest | None:
        row = self.db.execute("SELECT manifest FROM experts WHERE expert_id=?", (expert_id,)).fetchone()
        if not row: return None
        data = json.loads(row[0])
        data["seeds"] = tuple(data.get("seeds", ()))
        return ExpertManifest(**data)

    def promote(self, expert_id: str, expected: str | None = None) -> ExpertManifest:
        row = self.db.execute("SELECT manifest,stage FROM experts WHERE expert_id=?", (expert_id,)).fetchone()
        if not row: raise KeyError(expert_id)
        current = row[1]
        if expected is not None and current != expected:
            raise ValueError("promotion compare-and-swap failed")
        if current not in _NEXT: raise ValueError(f"cannot promote {current}")
        stage = _NEXT[current]
        data = json.loads(row[0])
        if stage == "active" and (data.get("grade") != "A" or not data.get("reviewed", False)):
            raise PermissionError("active promotion requires reviewed Grade A")
        data["stage"] = stage
        data["manifest_hash"] = ""
        manifest = ExpertManifest(**data)
        cur = self.db.execute(
            "UPDATE experts SET manifest=?,stage=?,updated=? WHERE expert_id=? AND stage=?",
            (json.dumps(manifest.signed_dict(), sort_keys=True), stage, time.time(), expert_id, current))
        if cur.rowcount != 1: raise ValueError("promotion lease lost")
        self.db.commit()
        return manifest
