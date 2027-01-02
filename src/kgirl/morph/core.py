"""Shape a session around a request, remember what was opened, and evolve the shaping rules.

Each tool is scored by five signals: shared words, shared meaning (local embeddings, if Ollama is running), what you
opened for similar requests, what you open often, and what you usually open next. The weights of those signals are
the harness's genome. `evolve` searches for better weights on your older choices and adopts them only if they also do
better on your newest choices. It changes this state file only: never code, permissions or saved settings.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..control import core as control
from ..evolve import Descriptor, Evaluation, MapElites, Param, Space
from .needs import CUES, NEEDS, Need

SPACE = Space([Param("words", 0, 1), Param("meaning", 0, 1), Param("memory", 0, 1), Param("habit", 0, 1),
               Param("next", 0, 1), Param("spread", 0.3, 0.95), Param("half_life", 4, 120, log=True)])
DEFAULT = {"words": 0.5, "meaning": 0.5, "memory": 0.35, "habit": 0.1, "next": 0.15, "spread": 0.6, "half_life": 30.0}
SIGNALS = ("words", "meaning", "memory", "habit", "next")
MOST = 5              # tools shown at once
KEEP = 300            # choices remembered
FIRST_EVOLVE = 24     # choices needed before the first attempt
EVOLVE_EVERY = 10     # new choices needed between attempts
# Cosine similarity that counts as no match and as a full match, measured with nomic-embed-text on
# tests/morph/practice_requests.json: nonsense reached 0.54, real requests had a median of 0.70.
NEAR = (0.52, 0.75)
STOP = frozenset(["a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does", "for", "from", "get", "have", "help", "how", "i", "in", "is", "it", "like", "me", "my", "of", "on", "or", "please", "so", "some", "something", "that", "the", "there", "this", "to", "up", "us", "want", "was", "we", "what", "when", "where", "which", "will", "with", "would", "you", "your", "need"])


class MorphError(ValueError):
    """Unknown tool, missing input, or damaged state."""


@dataclass
class Shape:
    request: str
    tools: list[str]                                   # best first
    why: dict[str, str]
    settings: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    sure: bool = True


# ---------------------------------------------------------------- saved state

def state_dir() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or "~/.local/state").expanduser() / "kgirl" / "morph"


def _fresh() -> dict:
    return {"genome": dict(DEFAULT), "past": [], "choices": [], "tried_at": 0, "total": 0,
            "pinned": [], "hidden": [], "taught": {}, "learning": True, "session": None}


def load() -> dict:
    path = state_dir() / "state.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _fresh()
    except (OSError, ValueError) as exc:
        raise MorphError(f"cannot read {path}: {exc}. `forget --yes` starts again") from None
    state = _fresh()
    if not isinstance(data, dict) or any(type(data.get(k, v)) is not type(v) for k, v in state.items() if v is not None):
        raise MorphError(f"{path} is damaged. `forget --yes` starts again")
    state.update({k: v for k, v in data.items() if k in state})
    if set(state["genome"]) != set(DEFAULT):
        state["genome"], state["past"] = dict(DEFAULT), []
    return state


def _write(name: str, data: object) -> None:
    folder = state_dir()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(dir=folder)             # created readable by the owner only
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, folder / name)


def save(state: dict) -> None:
    _write("state.json", state)


def forget() -> None:
    for name in ("state.json", "phrases.json"):
        (state_dir() / name).unlink(missing_ok=True)


def needs(state: dict) -> dict[str, Need]:
    """Built-in tools plus the ones the user taught."""
    taught = {k: Need(v["title"], tuple(v["phrases"]), (tuple(v["step"]),)) for k, v in state["taught"].items()}
    return {**NEEDS, **taught}


# ---------------------------------------------------------------- reading a request

def words(text: str) -> list[str]:
    """Plain word stems. Anything with digits or symbols in it, or very long, is left out of what gets saved."""
    out = []
    for token in re.findall(r"\S+", text.lower().replace("’", "'")):
        token = token.strip(".,;:!?\"'()[]")
        if re.fullmatch(r"[a-z]+(?:-[a-z]+)*(?:'[a-z]+)?", token) and len(token) <= 20:
            for part in token.split("'")[0].split("-"):
                if part not in STOP and len(part) > 1:
                    out.append(re.sub(r"(?<=[a-z]{3})(?:ing|ed|es|s|e)$", "", part))
    return sorted(set(out))


def _word_scores(asked: list[str], tools: dict[str, Need]) -> dict[str, float]:
    bags = {name: [set(words(p)) for p in (*n.phrases, n.title)] for name, n in tools.items()}
    spread: dict[str, int] = {}
    for bag in bags.values():
        for w in set().union(*bag):
            spread[w] = spread.get(w, 0) + 1
    rare = {w: math.log(1 + len(bags) / spread[w]) for w in spread}
    total = sum(rare.get(w, 1.0) for w in asked) or 1.0
    return {name: 0.5 * max((sum(rare[w] for w in asked if w in p) / total for p in bag), default=0.0)
            + 0.5 * sum(rare[w] for w in asked if w in set().union(*bag)) / total for name, bag in bags.items()}


def local_embedder(texts: list[str]) -> np.ndarray:
    """Embeddings from Ollama on this computer, whatever OLLAMA_HOST says, so a request never leaves it here."""
    from ..harness.atlas.vectors import ollama_embedder
    return ollama_embedder(url="http://127.0.0.1:11434", timeout=20)(["search_query: " + t for t in texts])


def _meaning_scores(request: str, tools: dict[str, Need], embed: Callable | None) -> dict[str, float]:
    if embed is None:
        return {}
    texts = [p for n in tools.values() for p in (*n.phrases, n.title)]
    owner = [name for name, n in tools.items() for _ in range(len(n.phrases) + 1)]
    stamp = hashlib.sha256("\n".join(texts).encode()).hexdigest()
    try:
        try:
            cached = json.loads((state_dir() / "phrases.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cached = {}
        if not isinstance(cached, dict) or cached.get("stamp") != stamp:
            cached = {"stamp": stamp, "vectors": np.round(np.asarray(embed(texts), float), 5).tolist()}
            _write("phrases.json", cached)
        known, asked = np.asarray(cached["vectors"], float), np.asarray(embed([request]), float)[0]
        near = known @ asked / (np.linalg.norm(known, axis=1) * np.linalg.norm(asked) + 1e-9)
    except (OSError, ValueError, KeyError, IndexError):
        return {}                                      # no local model: the other signals still work
    best: dict[str, float] = {}
    for name, value in zip(owner, near):
        best[name] = max(best.get(name, -1.0), float(value))
    low, high = NEAR
    return {name: round(min(1.0, max(0.0, (v - low) / (high - low))), 3) for name, v in best.items()}


def _similar(a: list[str], b: list[str]) -> float:
    return len(set(a) & set(b)) / len(set(a) | set(b)) if a and b else 0.0


# ---------------------------------------------------------------- scoring

def _signals(choice: dict, before: list[dict], names: list[str], half_life: float) -> np.ndarray:
    """(tool, signal) matrix for one request, using only the choices made before it."""
    at = {n: i for i, n in enumerate(names)}
    m = np.zeros((len(names), len(SIGNALS)))
    for col, key in enumerate(("words", "meaning")):
        for name, v in choice[key].items():
            if name in at:
                m[at[name], col] = v
    followed = 0.0
    for age, old in enumerate(reversed(before)):
        row = at.get(old["opened"])
        if row is None:
            continue
        fade = 0.5 ** (age / half_life)
        m[row, 2] += fade * _similar(choice["asked"], old["asked"]) ** 2
        m[row, 3] += fade
        if choice["after"] and old["after"] == choice["after"]:
            m[row, 4] += fade
            followed += fade
    m[:, 2] = np.minimum(m[:, 2], 1.0)
    m[:, 3] /= m[:, 3].sum() or 1.0
    m[:, 4] *= followed / (followed + 1.0) / (followed or 1.0)      # one earlier choice is weak evidence
    return m


def _pick(m: np.ndarray, genome: dict[str, float], limit: int = MOST) -> list[int]:
    score = m @ np.array([genome[s] for s in SIGNALS])
    order = np.argsort(-score, kind="stable")[:limit]
    return [int(i) for i in order if score[i] > 0 and score[i] >= genome["spread"] * score[order[0]]]


def _value(shown: list[int], wanted: int) -> float:
    """1 for the right tool first and alone; less when it is lower or padded with others; 0 when missing."""
    return max(0.0, 1 / (shown.index(wanted) + 1) - 0.03 * (len(shown) - 1)) if wanted in shown else 0.0


def missing(need: Need) -> list[str]:
    return [p for p in need.requires if importlib.util.find_spec(p) is None]


def tighten(request: str) -> tuple[dict[str, str], list[str]]:
    """Session settings the wording asks for. A change that would add access is refused here, not just discouraged."""
    text, chosen, notes = " " + re.sub(r"[^a-z']+", " ", request.lower().replace("’", "'")) + " ", {}, []
    for cues, settings, note in CUES:
        if any(f" {c} " in text for c in cues):
            for name, value in settings.items():
                if value in (control.SETTINGS[name].risky or {}):
                    raise MorphError(f"refusing to loosen {name} for a session")
            chosen.update(settings)
            notes.append(note)
    return chosen, notes


_AUTO = object()


def shape(state: dict, request: str | None = None, embed: Callable | None | object = _AUTO) -> Shape:
    """Start a session for `request`, or reshape the current one after something was opened."""
    tools = {k: v for k, v in needs(state).items() if k not in state["hidden"]}
    if request is not None:
        request = request.strip()
        if not request:
            raise MorphError("say what you want to do")
        known = needs(state)
        asked = words(request)
        state["session"] = {"request": request, "asked": asked, "after": "", "words": _word_scores(asked, known),
                            "meaning": _meaning_scores(request, known, local_embedder if embed is _AUTO else embed),
                            "settings": tighten(request)[0]}
    session = state["session"]
    if not session:
        raise MorphError("no session yet; say what you want to do")
    names, genome = list(tools), state["genome"]
    m = _signals(session, state["choices"], names, genome["half_life"])
    top = [names[i] for i in _pick(m, genome)]
    evidence = m[:, :3].max(initial=0.0)
    sure = bool(top) and evidence >= 0.2
    if not sure:                                       # too little to go on: offer general starting points
        top = [n for n in dict.fromkeys([*top[:2], "chat", "terminal", "web"]) if n in tools]
    ready = [n for n in top if not missing(tools[n])]
    top = ready + [n for n in top if n not in ready]
    top += [n for n in state["pinned"] if n in tools and n not in top]
    reasons = ("matches your words", "close in meaning", "you opened this for a similar request",
               "you use this often", "you usually open this next")
    why = {}
    for name in top:
        part = m[names.index(name)] * np.array([genome[s] for s in SIGNALS])
        why[name] = reasons[int(part.argmax())] if part.max() > 0 else (
            "pinned" if name in state["pinned"] else "a good place to start")
        if missing(tools[name]):
            why[name] = f"not ready: needs the Python package {', '.join(missing(tools[name]))}"
    notes = [note for cues, settings, note in CUES if settings.items() <= session["settings"].items()]
    return Shape(session["request"], top, why, dict(session["settings"]), notes, sure)


# ---------------------------------------------------------------- opening a tool

def commands(need: Need, request: str, folder: Path, file: str = "") -> list[list[str]]:
    if missing(need):
        raise MorphError(f"{need.title} needs the Python package {', '.join(missing(need))}")
    asks_for = " ".join(a for step in need.steps for a in step)
    if "{request}" in asks_for and not request:
        raise MorphError("this tool needs to know what you want; add it in quotes after the name")
    if "{file}" in asks_for:
        found = [w for w in [file, *(t.strip("\"',;") for t in request.split())] if w and (folder / w).is_file()]
        if not found:
            raise MorphError("this tool needs a file; add its path after the name")
        file = str((folder / found[0]).resolve())
    values = {"{request}": request, "{folder}": str(folder), "{file}": file}
    filled = [[values.get(a, a) for a in step] for step in need.steps]
    for step in filled:
        if any(a.startswith("-") and a == request for a in step):
            raise MorphError("a request can't start with a dash")
    return filled


def launch(steps: list[list[str]], settings: dict[str, str], run: control.Run = subprocess.run) -> int:
    """Run each step through kgirl.control, which checks it and applies saved settings. Session limits win."""
    limits = {control.SETTINGS[n].env: (control.SETTINGS[n].values or {}).get(v, v) for n, v in settings.items()}
    for module, *args in steps:
        code = control.run_module(module, args, lambda command, env: run(command, env={**env, **limits}))
        if code:
            return code
    return 0


def record(state: dict, name: str) -> None:
    """Learn that `name` was opened for this session's request."""
    session = state["session"]
    if session is None:
        return
    if state["learning"] and session["settings"].get("local-only") != "on":      # a private session leaves no trace
        # Only the top few scores matter for replay, and keeping fewer keeps the file small.
        few = {k: {n: round(v, 3) for n, v in sorted(session[k].items(), key=lambda kv: -kv[1])[:10] if v > 0}
               for k in ("words", "meaning")}
        state["choices"] = [*state["choices"], {"asked": session["asked"], "after": session["after"], "opened": name,
                                                "day": time.strftime("%Y-%m-%d"), **few}][-KEEP:]
        state["total"] += 1
    session["after"] = name


# ---------------------------------------------------------------- evolution

def replay(state: dict, genome: dict[str, float], start: int = 0, stop: int | None = None) -> np.ndarray:
    """How well `genome` would have served each past choice, seeing only the choices before it."""
    names = [n for n in needs(state)]
    choices, out = state["choices"], []
    for i in range(start, len(choices) if stop is None else stop):
        if choices[i]["opened"] in names:
            shown = _pick(_signals(choices[i], choices[:i], names, genome["half_life"]), genome)
            out.append(_value(shown, names.index(choices[i]["opened"])))
    return np.array(out)


def due(state: dict) -> bool:
    return (state["learning"] and len(state["choices"]) >= FIRST_EVOLVE
            and state["total"] - state["tried_at"] >= EVOLVE_EVERY)


def evolve(state: dict, generations: int = 12) -> dict:
    """Search on the oldest two thirds, test once on the newest third, adopt only a clear improvement."""
    n = len(state["choices"])
    if n < FIRST_EVOLVE:
        raise MorphError(f"{n} of the {FIRST_EVOLVE} choices needed before it can evolve")
    if state["total"] - state["tried_at"] < EVOLVE_EVERY and state["tried_at"]:
        raise MorphError(f"{EVOLVE_EVERY - state['total'] + state['tried_at']} more choices needed, "
                         "so the next test uses new evidence")
    cut, current = n * 2 // 3, state["genome"]
    home = SPACE.encode(current)

    def judge(batch: np.ndarray) -> list[Evaluation]:
        out = []
        for x in batch:
            genome = SPACE.decode(x)
            fit = float(replay(state, genome, 0, cut).mean()) - 0.02 * float(np.mean((x - home) ** 2))
            out.append(Evaluation(fit, (genome["spread"], genome["memory"])))
        return out

    search = MapElites(SPACE, judge, [Descriptor("spread", 0.3, 0.95, 4), Descriptor("memory", 0, 1, 4)],
                       batch=24, init=48)
    best = SPACE.decode(search.run(generations).champion().x)
    old, new = replay(state, current, cut), replay(state, best, cut)
    gain = new - old
    error = float(gain.std(ddof=1) / math.sqrt(len(gain))) if len(gain) > 1 else math.inf
    better = float(gain.mean()) > max(0.02, 1.64 * error)
    state["tried_at"] = state["total"]
    if better:
        state["past"] = [*state["past"], current][-20:]
        state["genome"] = {k: round(v, 4) for k, v in best.items()}
    return {"adopted": better, "before": float(old.mean()), "after": float(new.mean()), "tested_on": len(gain)}


def undo(state: dict) -> None:
    if not state["past"]:
        raise MorphError("nothing to undo; it has not evolved yet")
    state["genome"] = state["past"].pop()
