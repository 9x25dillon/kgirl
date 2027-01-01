"""Standalone read-only seam for Claude's second/ways.py (#3809).

Public contract:
    ask(text: str) -> {"answer": str, "evidence": [paths], "confidence": float}

Read-only, local-only, never raises, and refuses mutating requests before any
subprocess starts. Requires existing atlas.db and soup.db so it never creates
files in an uninitialized state directory.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
from pathlib import Path

DEFAULT_PYTHON = Path.home() / ".kgirl/venv/bin/python3"
# The first kgirl found here is the one it talks to: an installed kgirl-unified, then the build it was made from.
KGIRL_PLACES = (
    Path("/usr/lib/kgirl-unified"),
    Path.home() / ".local/share/kgirl-unified",
    Path.home() / "fLOTENSUATION/worktrees/kgirl-unified-app",
    Path.home() / "work/kgirl-live",
)


def kgirl_source(code: Path | str | None = None) -> Path | None:
    """The folder that holds the `kgirl` package, or None."""
    code = code or os.environ.get("SECOND_KGIRL_CODE")
    for place in [Path(code)] if code else KGIRL_PLACES:
        for folder in (place / "src", place):
            if (folder / "kgirl").is_dir():
                return folder
        if code and (place / "src").is_dir():
            return place / "src"
    return None


_TRIGGER = re.compile(r"\b(?:nexus|kgirl)\b", re.IGNORECASE)
_TRAJ = re.compile(
    r"\b(?:trajector\w*|memor\w*|soup|history|journal|learn\w*)\b", re.IGNORECASE
)
_STATUS = re.compile(r"\b(?:status|how is|healthy|health|doing|state)\b", re.IGNORECASE)
_MUTATE = re.compile(
    r"\b(?:run|delete|remove|commit|push|merge|restart|install|change|edit|write|open|open_app|kill|wipe|forget|checkpoint|git)\b",
    re.IGNORECASE,
)

_CHILD_CODE = r"""
import json, os, sys
from pathlib import Path
from kgirl.harness.assistant import Assistant
from kgirl.harness.nexus import Nexus

mode = sys.argv[1]
goal = sys.argv[2]
home = Path(os.environ["KGIRL_HOME"])
atlas_db = home / "atlas.db"
soup_db = home / "soup.db"
if not atlas_db.exists() or not soup_db.exists():
    print(json.dumps({
        "answer": "No initialized kgirl state is present here yet.",
        "evidence": [],
        "confidence": 0.0,
    }))
    raise SystemExit(0)

a = Assistant(home)
try:
    nx = Nexus(a)
    if mode == "status":
        st = nx.status()
        import sqlite3
        db = sqlite3.connect(f"file:{home / 'atlas.db'}?mode=ro", uri=True)
        repos = db.execute("select count(*) from repos").fetchone()[0]
        atlas_payload = db.execute("select count(*) from files").fetchone()[0]
        db.close()
        counts = (st.get("trajectories") or {}).get("soup_counts") or {}
        frags = sum(v["n"] for k, v in counts.items() if k.startswith("active/"))
        waiting = sum(v["n"] for k, v in counts.items() if k.startswith("staged/"))
        soup = sqlite3.connect(f"file:{soup_db}?mode=ro", uri=True)
        try:
            live_rows = soup.execute(
                "select count(*) from fragments where status in ('active', 'staged')"
            ).fetchone()[0]
        finally:
            soup.close()
        result = {
            "answer": f"Nexus sees {repos} indexed repos and {frags} active memory fragments, with {waiting} more waiting for review. Read-only from here.",
            "evidence": [str(atlas_db), str(soup_db)],
            "confidence": 1.0,
            "counts": {
                "repos": int(repos),
                "active_fragments": int(frags),
                "waiting_fragments": int(waiting),
            },
        }
        if (repos == 0 and atlas_payload > 0) or (
            live_rows > 0 and frags + waiting == 0
        ):
            result["answer"] = (
                "Nexus found non-empty local stores but returned zero counts; "
                "the status report is not trusted."
            )
            result["confidence"] = 0.0
        print(json.dumps(result))
    elif mode == "trajectories":
        t = nx.inspect_trajectories()
        print(json.dumps({
            "answer": (
                f"Nexus counts {t.active_trajectories} active trajectories "
                f"({t.staged_trajectories} staged), {t.conversations} conversations, "
                f"and {t.approved_sft_exchanges} approved exchanges."
            ),
            "evidence": [str(atlas_db), str(soup_db)],
            "confidence": 1.0,
        }))
    elif mode == "explain":
        plan = nx.reason(goal)
        evidence = []
        for sym in (plan.live_symbols or [])[:6]:
            p = sym.get("path")
            if p and str(p) not in evidence:
                evidence.append(str(p))
        for tr in (plan.research_trajectories or [])[:3]:
            p = tr.get("package_or_doc")
            if p and str(p) not in evidence:
                evidence.append(str(p))
        answer = " ".join((plan.render() or "").split()) or "Nexus had nothing to add."
        conf = max(0.0, min(1.0, float(plan.confidence)))
        print(json.dumps({
            "answer": answer,
            "evidence": evidence,
            "confidence": conf,
        }))
    else:
        print(json.dumps({
            "answer": "Only read-only Nexus queries are allowed here.",
            "evidence": [],
            "confidence": 0.0,
        }))
finally:
    close = getattr(a, "close", None)
    if callable(close):
        close()
"""


def _result(
    answer: str, evidence: list[str] | None = None, confidence: float = 0.0
) -> dict:
    """Build the one public answer shape without truncating the answer."""
    clean = " ".join(str(answer or "").split())
    ev = [str(p) for p in (evidence or []) if p]
    try:
        conf = float(confidence)
    except (TypeError, ValueError):
        conf = 0.0
    if conf != conf:  # NaN check
        conf = 0.0
    return {
        "answer": clean,
        "evidence": ev,
        "confidence": max(0.0, min(1.0, conf)),
    }


def _mode_for(text: str) -> str:
    if _MUTATE.search(text):
        return "refuse"
    if _TRAJ.search(text):
        return "trajectories"
    if _STATUS.search(text):
        return "status"
    return "explain"


def classify_question(words: str) -> tuple[str, str] | None:
    """Classify explicit Nexus/kgirl questions without starting a subprocess."""
    text = (words or "").strip()
    if not text or not _TRIGGER.search(text):
        return None
    return _mode_for(text), text


def _table_count(db_path: Path, table: str, where: str = "") -> int:
    """Read a fixed table count without ever opening the database for writes."""
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        suffix = f" WHERE {where}" if where else ""
        return int(db.execute(f"SELECT COUNT(*) FROM {table}{suffix}").fetchone()[0])
    finally:
        db.close()


def _guard_reported_counts(
    atlas_db: Path,
    soup_db: Path,
    reported_repos: int,
    reported_fragments: int,
    reported_waiting: int,
) -> None:
    """Reject a report that says zero while its backing stores contain live rows."""
    atlas_rows = _table_count(atlas_db, "repos")
    soup_rows = _table_count(
        soup_db, "fragments", "status IN ('active', 'staged')"
    )
    if atlas_rows > 0 and int(reported_repos) <= 0:
        raise RuntimeError("Nexus reported zero indexed repos while atlas.db has rows")
    if soup_rows > 0 and int(reported_fragments) + int(reported_waiting) <= 0:
        raise RuntimeError("Nexus reported zero memory fragments while soup.db has rows")


def ask(
    text: str,
    *,
    code_dir: Path | None = None,
    home_dir: Path | None = None,
    python_exe: Path | None = None,
    timeout: float = 12.0,
) -> dict:
    """Query kgirl's Nexus read-only and return {answer, evidence, confidence}.

    Never raises and never runs mutating commands. Environment overrides
    SECOND_KGIRL_CODE and SECOND_KGIRL_HOME exist for isolated testing.
    """
    try:
        query = str(text or "").strip()
        if not query:
            return _result("Ask a question about Nexus or kgirl first.")
        mode = _mode_for(query)
        if mode == "refuse":
            return _result(
                "I can ask Nexus to check status or explain things, but I can't run or change anything."
            )
        code = kgirl_source(code_dir)
        home = Path(
            home_dir or os.environ.get("SECOND_KGIRL_HOME") or Path.home() / ".kgirl"
        )
        py = Path(
            python_exe or os.environ.get("SECOND_KGIRL_PYTHON") or DEFAULT_PYTHON
        )
        if code is None or not py.exists():
            return _result("I can't find the local kgirl copy to ask Nexus.")
        if not (home / "atlas.db").exists() or not (home / "soup.db").exists():
            return _result("No initialized kgirl state is present here yet.")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(Path.home()),
            "KGIRL_HOME": str(home),
            "KGIRL_LOCAL_ONLY": "1",
            "KGIRL_LIFE": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(code),
        }
        proc = subprocess.run(
            [str(py), "-B", "-c", _CHILD_CODE, mode, query[:400]],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return _result("I asked Nexus, but it couldn't read its state just now.")
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        if not isinstance(data, dict):
            return _result("Nexus gave back something I couldn't read.")
        counts = data.get("counts")
        if mode == "status" and isinstance(counts, dict):
            try:
                _guard_reported_counts(
                    home / "atlas.db",
                    home / "soup.db",
                    counts.get("repos", 0),
                    counts.get("active_fragments", 0),
                    counts.get("waiting_fragments", 0),
                )
            except (OSError, sqlite3.Error, RuntimeError):
                return _result(
                    "Nexus returned zero or inconsistent counts for non-empty local stores; "
                    "the status report is not trusted."
                )
        return _result(
            data.get("answer", "Nexus didn't have an answer."),
            data.get("evidence") if isinstance(data.get("evidence"), list) else [],
            data.get("confidence", 0.0),
        )
    except Exception:
        return _result("I couldn't reach Nexus just now.")
