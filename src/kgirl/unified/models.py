"""Which local models there are, which one is answering, and how training went: `kgirl-unified models`.

Everything is read from the running services and the training folder each time, and the same text is kept in
~/.local/state/kgirl/models.md for people and agents to read.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from .state import read, remember, state_dir

OLLAMA, LARGE_URL, LARGE = "http://127.0.0.1:11434", "http://127.0.0.1:8082", "kgirl-qwen4"
QUICK = "qwen2.5:7b"
TRAINING = Path.home() / "fLOTENSUATION/data/kgirl-teach"


def _get(url: str, body: dict | None = None, timeout: float = 3):
    req = urllib.request.Request(url, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def large_on() -> bool:
    return (_get(LARGE_URL + "/health", timeout=1) or {}).get("status") == "ok"


def brain() -> tuple[str, str]:
    """The server and model to think with: the one you picked, else the large one if it's on, else the quick one."""
    if picked := read().get("voice_model"):
        return OLLAMA, picked
    return (LARGE_URL, "qwen4") if large_on() else (OLLAMA, QUICK)


def local() -> list[dict]:
    """Ollama's models, with whether each can use tools and how much it can read at once."""
    found = []
    for m in (_get(OLLAMA + "/api/tags") or {}).get("models", []):
        more = _get(OLLAMA + "/api/show", {"model": m["name"]}) or {}
        reads = next((v for k, v in (more.get("model_info") or {}).items() if k.endswith(".context_length")), None)
        found.append({"name": m["name"].removesuffix(":latest"), "gb": m["size"] / 1e9, "size": m["details"].get("parameter_size", ""),
                      "packed": m["details"].get("quantization_level", ""), "reads": reads,
                      "tools": "tools" in (more.get("capabilities") or [])})
    return sorted(found, key=lambda m: -m["gb"])


def last_training(root: Path = TRAINING) -> str:
    """The newest nightly run's own verdict."""
    logs = sorted(root.glob("*/runs/*/ablated_dual_autopilot.log"), key=lambda p: p.parent.name)
    if not logs:
        return "no runs yet"
    text, when = logs[-1].read_text(errors="replace"), logs[-1].parent.name
    when = dt.datetime.strptime(when, "%Y%m%dT%H%M%SZ").replace(tzinfo=dt.timezone.utc).astimezone().strftime("%-d %B, %H:%M")
    start = text.rfind("\n{\n")
    try:
        end = json.JSONDecoder().raw_decode(text[start + 1:])[0] if start >= 0 else {}
    except ValueError:
        end = {}
    if not end:
        return f"{when}: it stopped before giving a result. See {logs[-1]}"
    before, after = end.get("baseline_nll"), end.get("final_inference_nll")
    score = f" Its error went from {before:.2f} to {after:.2f} (lower is better)." if before and after else ""
    failed = [g for g, ok in (end.get("temper_gates") or {}).items() if not ok]
    why = [f"checks {' and '.join(failed)} failed"] if failed else []
    if end.get("judge_text") == "UNAVAILABLE":
        why.append("the judge model wasn't running")
    status = str(end.get("status", "unknown")).replace("_", " ")
    return f"{when}: {status}.{score}" + (f" Reason: {', and '.join(why)}." if why else "")


def _out(*argv: str) -> str:
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def expert_lines() -> list[str]:
    from .everything import LEARN, expert
    when = _out("systemctl", "--user", "show", "-P", "NextElapseUSecRealtime", LEARN + ".timer")
    return [*expert().lines(), f"Next lesson: {when or 'not scheduled. `kgirl-unified up` schedules it'}"]


def ask_expert(words: str) -> str:
    from .everything import expert
    got = _get(f"http://127.0.0.1:{expert().cfg.coder_port}/v1/chat/completions",
               {"messages": [{"role": "user", "content": words}], "max_tokens": 1500, "temperature": 0}, timeout=300)
    return got["choices"][0]["message"]["content"] if got else "the expert isn't running. `kgirl-unified up` starts it"


def use_expert(name: str) -> str:
    """Your word: which adapter the expert answers with. The swap is live."""
    from .everything import expert
    name = re.sub(r"^(?:the )?(newest|latest|new)(?: one)?$", "newest", name.lower().strip())
    name = re.sub(r"^night[ -]*0*(\d+)$", lambda m: f"night-{int(m[1]):03d}", re.sub(r"^the (?:base|original)$|^original$", "base", name))
    got = expert().use(name)
    return f"the expert now answers with {got['active']}. Before, it was {got['before']}" if got["ok"] else f"nothing was switched: {got['error']}"


def overview() -> str:
    url, name = brain()
    loaded = {m["name"] for m in (_get(OLLAMA + "/api/ps") or {}).get("models", [])}
    lines = [f"# kgirl's models, {dt.datetime.now():%-d %B %Y %H:%M}", "",
             f"- **Answering now:** {name}" + (" (the large 35B model)" if url == LARGE_URL else ""),
             "- **Chosen by:** " + ("you" if read().get("voice_model") else "accuracy: the large model when it's on, else " + QUICK)]
    if large_on():
        reads = ((_get(LARGE_URL + "/props") or {}).get("default_generation_settings") or {}).get("n_ctx")
        lines.append(f"- **Large model:** on, shared between the graphics card and memory, reads {reads} tokens at once")
    else:
        lines.append("- **Large model:** off. Say “use the large model”")
    if gpu := _out("nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"):
        lines.append(f"- **Graphics memory:** {gpu.replace(',', ' of')}")
    if free := re.search(r"Mem:\s+(\S+)\s+(\S+).*\s(\S+)$", _out("free", "-h"), re.M):
        lines.append(f"- **Memory:** {free[2]} used of {free[1]}, {free[3]} available")
    lines += ["", "## On this computer", "", "| Model | Size | Packed as | On disk | Reads at once | Can use tools | Loaded |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {m['name']} | {m['size']} | {m['packed']} | {m['gb']:.1f} GB | {m['reads'] or '?'} | {'yes' if m['tools'] else 'no'} | "
              f"{'yes' if {m['name'], m['name'] + ':latest'} & loaded else ''} |" for m in local()]
    timer = _out("systemctl", "--user", "show", "-P", "NextElapseUSecRealtime", "kgirl-dual-nightly.timer")
    lines += ["", "## Training", "", f"- **Last run:** {last_training()}", f"- **Next run:** {timer or 'not scheduled'}"]
    lines += ["", "## The coding expert", "", *[f"- {x}" for x in expert_lines()]]
    text = "\n".join(lines) + "\n"
    state_dir().mkdir(parents=True, exist_ok=True)
    (state_dir() / "models.md").write_text(text)
    return text


def use(name: str) -> str:
    """Switch the voice assistant to another model. "large" or "auto" goes back to the most accurate one."""
    asked = " ".join(name.lower().replace("the ", "").replace(" model", "").split())
    if asked in ("large", "auto", "qwen4", "35b", "big", "best"):
        remember(voice_model="")
        _out("ollama", "stop", QUICK)
        started = subprocess.run(["systemctl", "--user", "start", LARGE], capture_output=True, text=True, timeout=30, check=False)
        return "the large model is loading and answers from the next question" if started.returncode == 0 else \
            f"the large model isn't installed here, so {QUICK} answers"
    squash = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    want = QUICK if asked in ("quick", "fast", "small") else asked
    near = [m for m in local() if squash(want) in squash(m["name"])]
    exact = [m for m in near if squash(m["name"]) == squash(want)]
    if len(exact or near) != 1:
        return f"which one? {', '.join(m['name'] for m in near or local())}"
    picked = (exact or near)[0]
    if not picked["tools"]:
        return f"{picked['name']} can't use tools, so it could talk but not do anything. Nothing was switched"
    subprocess.run(["systemctl", "--user", "stop", LARGE], capture_output=True, timeout=60, check=False)   # it fills the graphics card
    remember(voice_model=picked["name"])
    return f"{picked['name']} answers from the next question"


def main(argv: list[str]) -> int:
    print(use(" ".join(argv[1:])) if argv[:1] == ["use"] and argv[1:] else overview())
    return 0
