"""Do a computer action only when the words themselves ask for it.

Reading, writing, editing, deleting, moving, or copying one named file,
making a folder, opening a program or page, and running one stated command
happen here. Anything that is not that shape is left for the rest of the mind.
Secrets, sudo and disk wipes are refused. Opening programs, sending and posting are in doer.py and screen.py.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

_READ = re.compile(
    r"^(?:please )?(?:read|show me|cat)(?: the)?(?: file)?\s+(\S.*)$", re.I
)
_WRITE = re.compile(
    r"^(?:please )?(?:write|save|create)(?: to| the file)?\s+(\S+?)\s*"
    r"(?:saying|with|containing|:)\s+([\s\S]+)$",
    re.I,
)
_APPEND = re.compile(
    r"^(?:please )?append\s+([\s\S]+?)\s+(?:to|onto)(?: the file)?\s+(\S+)$",
    re.I,
)
_EDIT = re.compile(
    r"^(?:please )?(?:in|inside|edit)(?: the file)?\s+(\S+?)\s+"
    r"(?:and\s+)?(?:replace|change)\s+([\s\S]+?)\s+(?:with|to)\s+([\s\S]+)$",
    re.I,
)
_CHANGE_IN = re.compile(
    r"^(?:please )?(?:replace|change)\s+([\s\S]+?)\s+(?:with|to)\s+"
    r"([\s\S]+?)\s+in(?: the file)?\s+(\S+)$",
    re.I,
)
_DELETE = re.compile(
    r"^(?:please )?(?:delete|remove)(?: the)? file\s+(\S+)$", re.I
)
_MOVE = re.compile(
    r"^(?:please )?(?:move|mv|rename)\s+(\S+)\s+(?:to|into)\s+(\S+)$", re.I
)
_COPY = re.compile(
    r"^(?:please )?(?:copy|cp)\s+(\S+)\s+(?:to|into)\s+(\S+)$", re.I
)
_MKDIR = re.compile(
    r"^(?:please )?(?:mkdir|make directory|make folder)\s+(\S+)$", re.I
)
_LIST = re.compile(
    r"^(?:please )?(?:list|ls)(?: the)?(?: folder| directory| dir)?\s+(\S+)$",
    re.I,
)
_RUN = re.compile(r"^(?:please )?run\s+(\S.*?)(?:\s+in\s+(\S+))?$", re.I)
_OPEN = re.compile(r"^(?:please )?(?:open|launch|start)\s+(\S.*)$", re.I)
_POST = re.compile(
    r"^(?:please )?(?:tweet|toot|post to|dm|send (?:a|an) (?:message|email|dm))\b",
    re.I,
)
_BLOCKED = {
    "sudo",
    "su",
    "pkexec",
    "doas",
    "mkfs",
    "dd",
    "shutdown",
    "reboot",
    "poweroff",
    "halt",
    "passwd",
    "chown",
    "visudo",
    "mount",
    "umount",
}
_SHELLS = {"bash", "sh", "zsh", "fish", "dash"}
_SECRET_DIRS = {".ssh", ".gnupg", ".aws", ".kube"}
_APP_SKIP = {
    "it",
    "this",
    "that",
    "up",
    "over",
    "now",
    "listening",
    "talking",
    "again",
    "please",
    "there",
    "here",
    "desk",
    "mic",
    "microphone",
    "the",
    "a",
    "an",
    "my",
    "your",
    "something",
    "anything",
}
_READ_CAP = 400_000
_WRITE_CAP = 200_000
_OUT_CAP = 12_000


def act(text, *, opener=None, runner=None, undo_dir=None):
    """Carry out one explicit request, or return None if these words are not one."""
    raw = _prepare(" ".join((text or "").strip().split()))
    if not raw:
        return None
    if _POST.match(raw):
        return None  # kgirl opens the page, you say what to type, and sending waits for a yes
    if m := _READ.match(raw):
        return _read(_as_path(m[1]))
    if m := _WRITE.match(raw):
        return _write(_as_path(m[1]), m[2], undo_dir)
    if m := _APPEND.match(raw):
        return _append(_as_path(m[2]), m[1], undo_dir)
    if m := _EDIT.match(raw):
        return _edit(_as_path(m[1]), m[2], m[3], undo_dir)
    if m := _CHANGE_IN.match(raw):
        return _edit(_as_path(m[3]), m[1], m[2], undo_dir)
    if m := _DELETE.match(raw):
        return _delete(_as_path(m[1]), undo_dir)
    if m := _MOVE.match(raw):
        return _move(_as_path(m[1]), _as_path(m[2]), undo_dir)
    if m := _COPY.match(raw):
        return _copy(_as_path(m[1]), _as_path(m[2]), undo_dir)
    if m := _MKDIR.match(raw):
        return _mkdir(_as_path(m[1]))
    if m := _LIST.match(raw):
        return _list(_as_path(m[1]))
    if m := _RUN.match(raw):
        return _run(m[1], m[2], runner)
    if m := _OPEN.match(raw):
        return _open(m[1].strip(), opener)
    return None


def risky(text) -> str:
    """The question to ask before doing this, if the words were heard and not typed. Empty if there's no need."""
    raw = _prepare(" ".join((text or "").strip().split()))
    for shape, verb, which in ((_DELETE, "Delete", 1), (_MOVE, "Move", 1), (_WRITE, "Write over", 1), (_EDIT, "Change", 1),
                               (_CHANGE_IN, "Change", 3), (_APPEND, "Add to", 2), (_COPY, "Copy over", 2)):
        if m := shape.match(raw):
            path = _as_path(m[which])
            if path is None or verb.endswith("over") and not path.exists():
                return ""
            return f"{verb} {path}" + (f" to {m[2]}" if verb == "Move" else "")
    m = _RUN.match(raw)
    return f"Run {m[1]}" if m else ""


_PATH_WORD = re.compile(
    r"(?i)\b(?:tilde|slash)\b(?:\s+(?!saying\b|with\b|containing\b|replace\b|change\b|to\b|into\b|and\b|in\b)(?:slash|dot|tilde|[^\s]+))*"
)


def _prepare(text: str) -> str:
    """Turn 'tilde slash notes slash a dot txt' into '~/notes/a.txt' before matching."""
    return _PATH_WORD.sub(lambda m: _spoken(m.group(0)), text)


def _spoken(chunk: str) -> str:
    s = chunk.strip().strip("'\"")
    s = re.sub(r"(?i)\btilde\b", "~", s)
    s = re.sub(r"(?i)^slash\b", "/", s)
    s = re.sub(r"(?i)\s+slash\s+", "/", s)
    s = re.sub(r"(?i)\s+dot\s+", ".", s)
    return s.replace(" /", "/").replace("/ ", "/")


def _as_path(chunk: str):
    raw = _spoken(chunk).strip()
    if not raw or " " in raw:
        return None
    if not (raw.startswith(("~", "/")) or "/" in raw or "." in Path(raw).name):
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = Path.home() / path
    try:
        return path.resolve(strict=False)
    except OSError:
        return None


def _secret(path: Path) -> bool:
    if any(part.lower() in _SECRET_DIRS for part in path.parts):
        return True
    name = path.name.lower()
    if name.startswith(".env") or name in {
        ".netrc",
        ".pgpass",
        "credentials.json",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
    }:
        return True
    if name.endswith((".pem", ".key", ".p12", ".pfx")):
        return True
    text = str(path).lower()
    return "kgirl-teach/private" in text or "claude-audit" in text


def _allowed(path: Path) -> bool:
    roots = [Path.home().resolve(), Path("/tmp").resolve()]
    for extra in (Path("/mnt"), Path("/run/media")):
        if extra.is_dir():
            roots.append(extra.resolve())
    try:
        real = path.resolve(strict=False)
    except OSError:
        return False
    return any(real == root or root in real.parents for root in roots)


def _closed():
    return "That file stays closed."


def _backup(path: Path, undo_dir):
    if not path.is_file():
        return None
    dest_root = Path(undo_dir) if undo_dir else Path.home() / ".local/share/second/undo"
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / f"{path.name}.{os.getpid()}"
    n = 0
    while dest.exists():
        n += 1
        dest = dest_root / f"{path.name}.{os.getpid()}.{n}"
    dest.write_bytes(path.read_bytes())
    return dest


def _read(path):
    if path is None:
        return None
    if _secret(path):
        return _closed()
    if not path.is_file():
        return "I can't find that file."
    if path.stat().st_size > _READ_CAP:
        return "That file is too big for me to lay out. Paste the part you want."
    raw = path.read_bytes()
    try:
        text = raw.decode()
    except UnicodeDecodeError:
        return "That isn't a plain text file."
    if "\0" in text:
        return "That isn't a plain text file."
    return text.strip("\n") or "That file is empty."


def _write(path, content, undo_dir):
    if path is None:
        return None
    if _secret(path) or not _allowed(path):
        return _closed()
    if path.exists() and not path.is_file():
        return "That's a folder. Name one file."
    body = content.strip("\n")
    if not body:
        return "Write what?"
    if len(body) > _WRITE_CAP:
        return "That's more than I can put in a file at once."
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = _backup(path, undo_dir) if path.exists() else None
    path.write_text(body + ("" if body.endswith("\n") else "\n"))
    note = f" The previous copy is {saved}." if saved else ""
    return f"Wrote {path}.{note}"


def _append(path, content, undo_dir):
    if path is None:
        return None
    if _secret(path) or not _allowed(path):
        return _closed()
    if not path.is_file():
        return "I can't find that file."
    extra = content.strip("\n")
    if not extra:
        return "Append what?"
    if len(extra) > _WRITE_CAP:
        return "That's more than I can put in a file at once."
    try:
        existing = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return "That isn't a plain text file."
    saved = _backup(path, undo_dir)
    with path.open("a", encoding="utf-8") as handle:
        if existing and not existing.endswith("\n"):
            handle.write("\n")
        handle.write(extra + "\n")
    note = f" The previous copy is {saved}." if saved else ""
    return f"Added that to {path}.{note}"


def _edit(path, old, new, undo_dir):
    if path is None:
        return None
    if _secret(path) or not _allowed(path):
        return _closed()
    if not path.is_file():
        return "I can't find that file."
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return "That isn't a plain text file."
    old, new = old.strip(), new.strip()
    if not old:
        return "Change what?"
    count = text.count(old)
    if count == 0:
        return f"I couldn't find that in {path}."
    _backup(path, undo_dir)
    path.write_text(text.replace(old, new))
    return f"Changed {count} in {path}."


def _delete(path, undo_dir):
    if path is None:
        return None
    if _secret(path) or not _allowed(path):
        return _closed()
    if not path.exists():
        return "I can't find that file."
    if not path.is_file():
        return "That's a folder. Name one file."
    saved = _backup(path, undo_dir)
    path.unlink()
    return f"Deleted {path}. The previous copy is {saved}."


def _move(src, dst, undo_dir):
    if src is None or dst is None:
        return None
    if _secret(src) or _secret(dst) or not _allowed(src) or not _allowed(dst):
        return _closed()
    if src == dst:
        return "That's the same file."
    if not src.exists():
        return "I can't find that file."
    if not src.is_file():
        return "That's a folder. Name one file."
    if dst.exists() and not dst.is_file():
        return "That's a folder. Name one file."
    saved = _backup(dst, undo_dir) if dst.exists() else None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    note = f" The previous copy is {saved}." if saved else ""
    return f"Moved {src} to {dst}.{note}"


def _copy(src, dst, undo_dir):
    if src is None or dst is None:
        return None
    if _secret(src) or _secret(dst) or not _allowed(src) or not _allowed(dst):
        return _closed()
    if not src.is_file():
        return "I can't find that file."
    if dst.exists() and not dst.is_file():
        return "That's a folder. Name one file."
    saved = _backup(dst, undo_dir) if dst.exists() else None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(src), str(dst))
    note = f" The previous copy is {saved}." if saved else ""
    return f"Copied {src} to {dst}.{note}"


def _mkdir(path):
    if path is None:
        return None
    if _secret(path) or not _allowed(path):
        return _closed()
    if path.exists() and not path.is_dir():
        return "That's a file. Name a folder."
    path.mkdir(parents=True, exist_ok=True)
    return f"Made {path}."


def _list(path):
    if path is None:
        return None
    if _secret(path):
        return _closed()
    if not path.is_dir():
        return "I can't find that folder."
    names = sorted(p.name for p in path.iterdir())
    if not names:
        return "That folder is empty."
    shown, more = names[:40], len(names) - 40
    tail = f"\nAnd {more} more." if more > 0 else ""
    return "\n".join(shown) + tail


def _run(command, where, runner):
    try:
        argv = _split(command)
    except ValueError:
        return "I couldn't tell that command apart."
    if not argv:
        return None
    if argv[0].startswith("~"):
        argv[0] = str(Path(argv[0]).expanduser())
    program = Path(argv[0]).name
    if program in _BLOCKED or program in _SHELLS and "-c" in argv[1:]:
        return "I won't run that."
    if program == "rm" and (
        len(argv) != 2 or argv[1].startswith("-") or any(c in argv[1] for c in "*?[")
    ):
        return "Say the one file to delete, with no flags."
    joined = " ".join(argv)
    if re.search(r"\bmkfs\b|of=/dev/", joined):
        return "I won't run that."
    if runner is None and "/" not in argv[0] and shutil.which(argv[0]) is None:
        return None
    cwd = Path.home()
    if where:
        cwd = _as_path(where)
        if cwd is None or not cwd.is_dir() or not _allowed(cwd) or _secret(cwd):
            return "I can't use that folder."
    go = runner or _default_run
    try:
        code, out = go(argv, str(cwd))
    except Exception as e:
        return f"I couldn't run that: {e}"
    out = (out or "").strip()
    if len(out) > _OUT_CAP:
        out = out[:_OUT_CAP] + "\n\u2026"
    head = f"Finished ({code})." if code == 0 else f"It stopped ({code})."
    return head if not out else head + "\n" + out


def _split(command: str) -> list[str]:
    import shlex

    return shlex.split(command, posix=True)


def _default_run(argv, cwd):
    try:
        done = subprocess.run(
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=25,
        )
    except subprocess.TimeoutExpired:
        return 124, "That ran too long, so I stopped it."
    except FileNotFoundError:
        return 127, "I can't find that program."
    return done.returncode, (done.stdout or "") + (done.stderr or "")


def _open(target, opener):
    spoken = _spoken(target)
    spoken = re.sub(
        r"^(?:the\s+)?(?:file|folder|directory|dir|app|program|application)\s+",
        "",
        spoken,
        count=1,
        flags=re.I,
    ).strip()
    if re.match(r"https?://", spoken):
        _launch("url", spoken, opener)
        return f"Opened {spoken}."
    path = _as_path(spoken)
    if path is not None and (spoken.startswith(("~", "/", "tilde")) or "/" in spoken):
        if _secret(path):
            return _closed()
        if path.is_dir():
            _launch("path", str(path), opener)
            return f"Opened the folder {path}."
        if path.is_file():
            return _read(path)
        return "I can't find that."
    parts = spoken.split()
    if not parts or len(parts) > 2 or any(p.lower() in _APP_SKIP for p in parts):
        return None
    if not all(re.fullmatch(r"[A-Za-z0-9_.+-]+", p) for p in parts):
        return None
    if opener is None:
        return None  # kgirl knows which programs are really here
    _launch("app", parts[0], opener)
    return f"Opened {parts[0]}."


def _launch(kind, target, opener):
    if opener is not None:
        opener(kind, target)
        return
    if kind == "app":
        desktop = target if target.endswith(".desktop") else target
        try:
            subprocess.run(["gtk-launch", desktop], timeout=5, check=False)
            return
        except (OSError, subprocess.TimeoutExpired):
            pass
        binary = shutil.which(target)
        if not binary:
            raise OSError(target)
        subprocess.Popen(
            [binary],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    subprocess.Popen(
        ["xdg-open", target],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
