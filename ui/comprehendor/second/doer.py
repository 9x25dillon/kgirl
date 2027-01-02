"""Hands over to kgirl the things that need looking, opening or changing on this computer.

kgirl's own agent runs beside this as one process, started the first time it's needed. It is told what you asked,
says what it's doing, and asks before it changes anything.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from pathlib import Path

import nexus_seam

_VERB = (r"(?:open|launch|start|stop|restart|close|quit|play|pause|resume|skip|mute|unmute|install|update|rename|move|copy|delete|remove|"
         r"trash|make|create|put|add|append|save|change|replace|set|find|search|look (?:for|up|in|at|through)|check|list|count|show me|read|run|"
         r"turn|tell me|build|clone|download|go to|browse|summari[sz]e|use|load|unload|switch to)")
_ALONE = r"(?:launch|play|pause|resume|skip|mute|unmute|restart|rename|trash|install|browse)"
_THING = (r"files?|folders?|director(?:y|ies)|downloads|documents|desktop|pictures|videos|music|song|track|volume|sound|apps?|programs?|"
          r"browser|windows?|terminal|console|containers?|docker|images?|services?|process(?:es)?|daemon|server|disk|drive|memory|ram|gpu|cpu|"
          r"graphics card|battery|wi-?fi|network|updates?|packages?|repos?|repositor(?:y|ies)|branch|commits?|git|logs?|pdfs?|wavs?|mp3s?|"
          r"screenshots?|websites?|tabs?|facebook|instagram|youtube|reddit|twitter|discord|soundcloud|spotify|e-?mails?|inbox|models?|"
          r"training|adapters?|kgirl|computer|system")
_PLACE = re.compile(r"(?:^|\s)(?:~/|/\w)|\b[\w-]+\.(?!com\b)[a-z][a-z0-9]{1,5}\b", re.I)
_OPEN = re.compile(r"(?:open|launch|start)(?: up)? (?:the |my )?([\w .+-]{2,40}?)(?: app| program)?(?: for me)?", re.I)
_LEAD = re.compile(r"^(?:(?:please|now|then|and|okay|ok|hey|kgirl|can you|could you|would you|will you|i want you to|i need you to|go ahead and)[, ]+)+", re.I)
_YES = r"yes|yeah|yep|yup|yes please|do it|go ahead|sure|okay|ok|please do|send it|post it|go on"
_NO = r"no|nope|no thanks|don'?t|cancel|stop|never ?mind|leave it"


def plain(words: str) -> str:
    return _LEAD.sub("", " ".join((words or "").split())).rstrip(".!? ")


def says(words: str) -> bool | None:
    """True for a yes, False for a no, None for anything else."""
    t = re.sub(r"[^a-z' ]", "", (words or "").lower().replace("’", "'")).strip()
    return True if re.fullmatch(_YES, t) else False if re.fullmatch(_NO, t) else None


def wanted(words: str) -> bool:
    """Do these words ask for something on this computer, and not for a chat about it?"""
    t = plain(words)
    if len(t) > 1500 or not re.search(r"\w", t):
        return False
    if re.match(r"(?:how (?:do|can|would|should) (?:i|you)|why|what(?:'s| is) an? )\b", t, re.I):
        return False
    if _OPEN.fullmatch(t):
        return True
    starts = re.match(_VERB + r"\b", t, re.I)
    if starts and (re.search(rf"\b(?:{_THING})\b", t, re.I) or _PLACE.search(t) or re.match(_ALONE + r"\b", t, re.I)):
        return True
    if re.match(r"(?:how|when|did) .*\b(?:training|kgirl|models?|the expert)\b|ask (?:the|your) expert\b", t, re.I) or \
            re.search(r"\b(?:what|which|any|list|show)\b.*\bproposals?\b|^(?:draft|propose) (?:a|an|the)\b.*\b(?:hook|instructions?|settings?|config)\b", t, re.I):
        return True
    asks = re.match(r"(?:what|which|how (?:many|much|big|full)|where|when|who|is|are|do i|did)\b", t, re.I)
    return bool(asks and (_PLACE.search(t) or re.search(
        rf"\b(?:my|this|on|in|running|open|installed|newest|latest|biggest|free|used)\b.*\b(?:{_THING})\b|"
        rf"\b(?:{_THING})\b.*\b(?:running|open|installed|newest|latest|biggest|free|used|do i have|are there|is there)\b", t, re.I)))


class Doer:
    """One request at a time. Another that arrives meanwhile waits its turn."""

    def __init__(self, start=None):
        self.start, self.child, self.lock = start or self._start, None, threading.Lock()

    @staticmethod
    def _start():
        source = nexus_seam.kgirl_source()
        python = Path(os.environ.get("SECOND_KGIRL_PYTHON") or nexus_seam.DEFAULT_PYTHON)
        if source is None or not python.exists():
            raise OSError("kgirl isn't here")
        return subprocess.Popen([str(python), "-m", "kgirl.unified.assist"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=Path.home(),
                                env={**os.environ, "PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"})

    def _tell(self, **line):
        self.child.stdin.write(json.dumps(line) + "\n")
        self.child.stdin.flush()

    def _turn(self, line, step, ask) -> dict:
        self._tell(**line)
        for raw in self.child.stdout:
            try:
                got = json.loads(raw)
            except ValueError:
                continue
            if "ask" in got:
                self._tell(answer=bool(ask(got["ask"], got.get("detail", ""))))
            elif "step" in got:
                step(got["step"])
            elif "say" in got:
                return got
        raise OSError("it stopped")

    def do(self, words, step=lambda s: None, ask=lambda q, d: False) -> str:
        with self.lock:
            try:
                if self.child is None or self.child.poll() is not None:
                    self.child = self.start()
                if (m := _OPEN.fullmatch(plain(words))) and len(m[1].split()) < 4:
                    got = self._turn({"open": m[1]}, step, ask)
                    if not got.get("failed"):
                        return got["say"]
                return self._turn({"do": words}, step, ask)["say"]
            except OSError:
                self.close()
                return "I couldn't reach kgirl to do that. Nothing more will happen until you ask again."

    def close(self):
        child, self.child = self.child, None
        if child:
            child.kill()
            child.wait(3)
