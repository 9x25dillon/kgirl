"""Find the kgirl tools that fit what was asked, and open the one they pick.

kgirl.morph does the choosing, on this computer, and learns from what is opened.
Nothing opens until they pick one. It opens in its own window, where they can see it.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import nexus_seam
from agents import _folder, _window
from hands import _allowed, _as_path, _secret

_ASK = (
    re.compile(
        r"^(?:hey |ok |please )?kgirl[,:]? (?:please |can you |could you )?"
        r"(?:help me(?: to| with)?|i(?:'d| would)? (?:want|need|like)(?: to)?|find me (?:a |the )?tools? (?:for|to)) (\S.*)$",
        re.I | re.S,
    ),
    re.compile(r"^(?:please )?(?:use kgirl to|help me use kgirl to) (\S.*)$", re.I | re.S),
    re.compile(r"^(?:which|what) kgirl tools? (?:can|could|should|would|do|is|are|for|to)\b (?:i use )?(?:for |to |good for )?(\S.*)$", re.I | re.S),
)
_NUMBER = {w: n for n, ws in enumerate(("1 one first", "2 two second", "3 three third", "4 four fourth", "5 five fifth"), 1)
           for w in ws.split()}
_PICK = re.compile(
    rf"^(?:please )?(?:(?:open|run|start|pick|use) (?:number |the |option )?|number |option |the )({'|'.join(_NUMBER)})(?: one)?"
    r"(?:(?: (?:in|on|with|for))? (\S.*))?$",
    re.I,
)
_FRESH = 600  # seconds a list stays open to being picked from
_SAY = 3  # how many to name; more is hard to hold in your head
_CHILD = r"""
import json, sys
from kgirl.morph import core
state = core.load()
shape = core.shape(state, sys.argv[1])
core.save(state)
known = core.needs(state)
def wants(name, what): return any(what in part for step in known[name].steps for part in step)
print(json.dumps({"sure": bool(shape.sure), "notes": shape.notes, "tools": [
    {"name": n, "title": known[n].title, "lacks": core.missing(known[n]),
     "file": wants(n, "{file}"), "project": "--repo" in sum((list(s) for s in known[n].steps), [])}
    for n in shape.tools]}))
"""


class Toolbox:
    def __init__(self):
        self.shown, self.at, self.folder = [], 0.0, None

    def wants(self, text) -> bool:
        t = " ".join((text or "").split())
        return _asked(t) is not None or bool(self._open() and _PICK.match(t.rstrip(".!")))

    def answer(self, text, *, launcher=None) -> str:
        t = " ".join((text or "").split())
        asked = _asked(t)
        if asked is not None:
            return self._find(asked)
        m = _PICK.match(t.rstrip(".!"))
        if not m or not self._open():
            return "Say “kgirl, help me” and what you want to do."
        return self._pick(_NUMBER[m[1].lower()], (m[2] or "").strip(), launcher)

    def _open(self):
        return self.shown and time.monotonic() - self.at < _FRESH

    def _find(self, asked) -> str:
        self.shown = []
        m = re.search(r"\s+in\s+((?:~|/)\S+?)[.?!]?$", asked)
        self.folder = m[1] if m else None
        found = _ask_morph(asked)
        if not found:
            return "I couldn't reach kgirl's tools just now."
        self.shown, self.at = found["tools"][:_SAY], time.monotonic()
        if not self.shown:
            return "kgirl has nothing for that."
        lines = ["These fit:" if found["sure"] else "I'm not sure what fits. You could start with:"]
        for i, tool in enumerate(self.shown, 1):
            lacks = f" (needs {', '.join(tool['lacks'])} installed first)" if tool["lacks"] else ""
            lines.append(f"{i}. {tool['title']}{lacks}.")
        lines += [f"{note}." for note in found["notes"]]
        lines.append("Say “open number 1”.")
        return "\n".join(lines)

    def _pick(self, n, extra, launcher) -> str:
        if n > len(self.shown):
            return f"There are only {len(self.shown)} to pick from."
        tool = self.shown[n - 1]
        if tool["lacks"]:
            return f"{tool['title']} needs {', '.join(tool['lacks'])} installed first."
        more = []
        where = self.folder
        if tool["file"]:
            path = _as_path(extra) if extra else None
            if path is not None and _secret(path):
                return "That file stays closed."
            if path is None or not path.is_file() or not _allowed(path):
                return f"Which file? Say “open number {n} with ~/the-file.csv”."
            more = [str(path)]
        elif extra:
            where = extra
        if tool["project"] and not where:
            return f"Which project folder? Say “open number {n} in ~/my-project”."
        folder, err = _folder(where)
        if err:
            return err
        source = nexus_seam.kgirl_source()
        if source is None:
            return "I can't find kgirl on this computer."
        argv = ["env", f"PYTHONPATH={source}", str(nexus_seam.DEFAULT_PYTHON), "-B", "-m", "kgirl.unified",
                "morph", "open", tool["name"], *more]
        try:
            (launcher or _window)(argv, str(folder), tool["title"], True)
        except OSError as e:
            return f"I couldn't open it: {e}"
        return f"Opened “{tool['title']}” in its own window."


def _asked(t):
    for pattern in _ASK:
        if m := pattern.match(t):
            return m[1].strip()
    return None


def _ask_morph(asked, timeout=45):
    source = nexus_seam.kgirl_source()
    if source is None or not nexus_seam.DEFAULT_PYTHON.exists():
        return None
    env = {k: os.environ[k] for k in ("PATH", "XDG_STATE_HOME", "XDG_CONFIG_HOME") if k in os.environ}
    env |= {"HOME": str(Path.home()), "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        done = subprocess.run([str(nexus_seam.DEFAULT_PYTHON), "-c", _CHILD, asked[:400]], env=env,
                              capture_output=True, text=True, timeout=timeout, check=False)
        return json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None
