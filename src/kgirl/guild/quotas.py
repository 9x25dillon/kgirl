from __future__ import annotations
import sqlite3, time
from pathlib import Path
class QuotaLedger:
    LIMITS = {"session": (600, 20), "group": (900, 40), "global": (1800, 200)}
    def __init__(self, home: str | Path):
        root = Path(home).expanduser() / "guild"; root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "guild.db")
        self.db.execute("CREATE TABLE IF NOT EXISTS quota(scope TEXT, key TEXT, window REAL, cpu_s REAL, mib REAL, PRIMARY KEY(scope,key,window))")
        self.db.commit()
    def charge(self, scope: str, key: str, cpu_s: float, mib: float, now: float | None = None) -> bool:
        if scope not in self.LIMITS: raise ValueError(scope)
        now = time.time() if now is None else float(now); window = int(now // 3600)
        row = self.db.execute("SELECT cpu_s,mib FROM quota WHERE scope=? AND key=? AND window=?",
                              (scope,key,window)).fetchone()
        used = (float(row[0]), float(row[1])) if row else (0.0, 0.0)
        cap = self.LIMITS[scope]
        if used[0] + cpu_s > cap[0] or used[1] + mib > cap[1]: return False
        self.db.execute("INSERT OR REPLACE INTO quota VALUES(?,?,?,?,?)",
                        (scope,key,window,used[0]+cpu_s,used[1]+mib)); self.db.commit(); return True
