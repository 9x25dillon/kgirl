"""Open a coding agent and hand it work, only when the words ask for that.

The agent keeps its own permission prompts. This never adds skip-permission,
auto-approve, or full-exec flags. A secret folder is refused.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from hands import _allowed, _as_path, _prepare, _secret

_NAME = r"claude code|antigravity|claude|codex|agy|grok|kgirl"
_OPEN_ALL = re.compile(
    r"^(?:please )?(?:open|launch|start) (?:all )?(?:of )?(?:my |the )?(?:coding )?agents$",
    re.I,
)
_OPEN_AND = re.compile(
    rf"^(?:please )?(?:open|launch|start) (?:my |the )?(?:coding )?(?:agent )?({_NAME}) and (?:tell it to |ask it to |have it |dictate )?(\S.*)$",
    re.I,
)
_TELL = re.compile(
    rf"^(?:please )?(?:tell|ask|have) (?:my |the )?(?:coding )?(?:agent )?({_NAME}) (?:to |that )?(\S.*)$",
    re.I,
)
_DICTATE = re.compile(
    rf"^(?:please )?dictate (?:to |work to )?(?:my |the )?(?:coding )?(?:agent )?({_NAME})(?:\s*[:,]\s*|\s+to\s+|\s+that\s+|\s+)?(\S.*)?$",
    re.I,
)
_OPEN_ONE = re.compile(
    rf"^(?:please )?(?:open|launch|start) (?:my |the )?(?:coding )?(?:agent )?({_NAME})$",
    re.I,
)
_STOP = re.compile(
    r"^(?:please )?(?:stop dictating|stop talking to them|that(?:'s| is) enough)$",
    re.I,
)
_POST = re.compile(
    r"^(?:please )?(?:tweet|toot|post to|dm|send (?:a|an) (?:message|email|dm))\b",
    re.I,
)
_WHERE = re.compile(r"\s+in\s+((?:~|/)\S+)$")
LABEL = {
    "claude": "Claude Code",
    "codex": "Codex",
    "agy": "Antigravity",
    "grok": "Grok",
    "kgirl": "kgirl",
}
CREW = ("claude", "codex", "agy", "grok")


def take(text, *, launcher=None):
    """An explicit order to an agent, or None if these words are not one.

    A returned dict has reply, and maybe pending (wait for the next sentence)
    or clear (drop that wait).
    """
    raw = _prepare(" ".join((text or "").split()))
    if not raw:
        return None
    if _STOP.match(raw):
        return {"reply": "I won't dictate the next sentence.", "clear": True}
    if _OPEN_ALL.match(raw):
        return {"reply": _several(CREW, "", None, launcher)}
    if m := _OPEN_AND.match(raw):
        return {"reply": give(_who(m[1]), m[2], launcher=launcher)}
    if m := _TELL.match(raw):
        return {"reply": give(_who(m[1]), m[2], launcher=launcher)}
    if m := _DICTATE.match(raw):
        who = _who(m[1])
        if m[2] and m[2].strip():
            return {"reply": give(who, m[2], launcher=launcher)}
        return {
            "reply": f"Say the work. I'll give it to {LABEL[who]}.",
            "pending": who,
        }
    if m := _OPEN_ONE.match(raw):
        return {"reply": _one(_who(m[1]), "", None, launcher)}
    return None


def give(name, task, *, where=None, launcher=None):
    """Open one agent and give it this work."""
    who = _who(name)
    if who not in LABEL:
        return "I don't know that agent."
    task = _prepare(" ".join((task or "").split()))
    task, said_where = _split_where(task)
    if where is None:
        where = said_where
    if not task:
        return "Say the work."
    if _POST.match(task):
        return "I won't post or message anyone from here."
    return _one(who, task, where, launcher)


def _who(name: str) -> str:
    n = " ".join(name.lower().split())
    return {"claude code": "claude", "antigravity": "agy"}.get(n, n)


def _split_where(task: str):
    m = _WHERE.search(task)
    if not m:
        return task.strip(), None
    return task[: m.start()].strip(), m[1]


def _folder(where):
    if not where:
        return Path.home(), ""
    path = _as_path(where)
    if path is not None and _secret(path):
        return None, "That file stays closed."
    if path is None or not path.is_dir() or not _allowed(path):
        return None, "I can't use that folder."
    return path, ""


def _one(name, task, where, launcher):
    folder, err = _folder(where)
    if err:
        return err
    err = _start(name, task, folder, launcher, hold=bool(task) and name == "kgirl")
    if err:
        return err
    if task:
        return f"Gave {LABEL[name]} this work in {folder}: {task}"
    return f"Opened {LABEL[name]} in {folder}."


def _several(names, task, where, launcher):
    folder, err = _folder(where)
    if err:
        return err
    opened, failed = [], []
    for name in names:
        err = _start(name, task, folder, launcher, hold=False)
        (failed if err else opened).append(err or LABEL[name])
    if not opened:
        return failed[0]
    line = "Opened " + _join(opened) + f" in {folder}."
    if failed:
        line += " " + " ".join(failed)
    return line


def _join(names):
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _start(name, task, cwd, launcher, hold):
    argv = _argv(name, task, cwd)
    if shutil.which(argv[0]) is None:
        return f"I can't find {argv[0]}."
    go = launcher or _window
    try:
        go(argv, str(cwd), LABEL[name], hold)
    except OSError as e:
        return f"I couldn't open {LABEL[name]}: {e}"
    return ""


def _argv(name, task, cwd):
    if name == "agy":
        return ["agy", "--prompt-interactive", task] if task else ["agy"]
    if name == "kgirl":
        cmd = ["kgirl", "chat", "--dir", str(cwd)]
        if task:
            cmd.append(task)
        return cmd
    return [name, task] if task else [name]


def _window(argv, cwd, title, hold):
    if shutil.which("konsole") is None:
        raise OSError("konsole")
    cmd = ["konsole", "--separate", "--workdir", cwd, "-p", f"tabtitle={title}"]
    if hold:
        cmd.append("--hold")
    cmd += ["-e", *argv]
    subprocess.Popen(
        cmd,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
