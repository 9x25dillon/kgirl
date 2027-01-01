"""Stage-2 evaluation runner: serve a backend on the 240-item suite and emit `temper gate` rows.

Paired (seed, temperature) runs at Jev's served temperatures (0.1, 0.5, 0.9); item order per seed
comes from ChaosRNG (deterministic, reproducible). Scoring is the suite's independent oracle —
BLOCKED is never a win. Every row carries the served artifact sha so the gate can pin it.

Backends:
  - `ollama:<model>` (base arm)
  - `tauls:<active_dir>` (standalone tuned TA-ULS artifact dir)
  - `tauls-jev:<active_dir>+<ollama_smith_model>` (tiered specialist: TA-ULS serves Jev `DECIDE ONE OP:`
    decisions while `smith` serves `REPAIR SPEC` Python synthesis)
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Callable

from ..evolve.chaos import ChaosRNG
from ..harness.jev.ops import InvalidDecision, parse_decision
from ..harness.llm.base import Completion, Message
from .suite import SUITE_OPS, build_stage2_suite, score_response

TEMPS = (0.1, 0.5, 0.9)
SEEDS = (0.1618033988749895, 0.4142135623730951, 0.7320508075688772)

SYSTEM = (
    "You are a precise coding agent. Output exactly one line, no prose, no markdown fences.\n"
    "Decision tasks: OPEN <element-index> | EDIT <element-index> | SEARCH :: <query> | RUN | "
    "DONE :: <verified summary> | BLOCKED :: <reason>.\n"
    "Repair tasks that ask for a function: output a single Python function definition "
    "def <name>(...) -> float: with a correct body, and nothing else."
)


class TieredJevBackend:
    """Routes single-op Jev controller states (`DECIDE ONE OP:`) to `jev_backend` and code repair to `smith_backend`."""

    name = "tauls-jev"

    def __init__(self, jev_backend, smith_backend):
        self.jev = jev_backend
        self.smith = smith_backend
        self.model = f"{getattr(jev_backend, 'model', 'tauls')}+{getattr(smith_backend, 'model', 'smith')}"

    def available(self) -> bool:
        return bool(self.jev.available() and self.smith.available())

    @staticmethod
    def is_jev_prompt(messages: list[Message]) -> bool:
        """Route stateful Jev verification-loop transitions (`LAST_VERIFY:` + `DECIDE ONE OP:`) to TA-ULS,
        and open-vocabulary symbol search / code synthesis to Smith."""
        text = messages[-1].content if messages else ""
        return "DECIDE ONE OP:" in text and "LAST_VERIFY:" in text

    def complete(self, system: str, messages: list[Message], max_tokens: int = 128,
                 temperature: float = 0.2, stop: list[str] | None = None, **kwargs) -> Completion:
        if self.is_jev_prompt(messages):
            return self.jev.complete(system, messages, max_tokens=max_tokens, temperature=temperature,
                                     stop=stop, **kwargs)
        return self.smith.complete(system, messages, max_tokens=max_tokens, temperature=temperature,
                                   stop=stop, **kwargs)


def artifact_sha(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ollama_artifact_sha(model: str) -> str | None:
    try:
        proc = subprocess.run(["ollama", "show", model, "--modelfile"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if line.strip().startswith("FROM "):
            blob = Path(line.strip()[5:].strip())
            if blob.is_file():
                return artifact_sha(blob)
    return None


def make_backend(spec: str, *, device: str = "auto"):
    if spec.startswith("ollama:"):
        from ..harness.llm.ollama_backend import OllamaBackend
        return OllamaBackend(spec[len("ollama:"):], num_ctx=8192)
    if spec.startswith("tauls-jev:"):
        rest = spec[len("tauls-jev:"):]
        if "+" not in rest:
            raise ValueError("tauls-jev spec requires 'tauls-jev:<active_dir>+<ollama_model>'")
        art_dir, smith_model = rest.split("+", 1)
        from ..harness.llm.ollama_backend import OllamaBackend
        from ..harness.llm.tauls_backend import TAULSBackend
        return TieredJevBackend(TAULSBackend(art_dir, device=device), OllamaBackend(smith_model, num_ctx=8192))
    if spec.startswith("tauls:"):
        from ..harness.llm.tauls_backend import TAULSBackend
        return TAULSBackend(spec[len("tauls:"):], device=device)
    if spec.startswith("judge:"):
        from ..harness.llm.openai_backend import OpenAICompatBackend
        return OpenAICompatBackend(spec[len("judge:"):], model="qwen4-judge", name="judge")
    raise ValueError(
        f"unknown backend spec {spec!r}; use ollama:<model>, tauls:<active_dir>, tauls-jev:<dir>+<model>, or judge:<url>"
    )


def run_suite(backend, *, arm: str, artifact: str, temps: tuple[float, ...] = TEMPS,
              seeds: tuple[float, ...] = SEEDS, suite_seed: float = 0.4123, limit: int = 0,
              system: str = SYSTEM, max_tokens: int = 96, log: Callable = print) -> list[dict]:
    if arm not in ("base", "tuned"):
        raise ValueError("arm must be base or tuned")
    items = build_stage2_suite(suite_seed)
    if limit:
        items = items[:limit]
    rows: list[dict] = []
    for seed in seeds:
        rng = ChaosRNG(seed=seed)
        u = rng.uniform(len(items))
        order = sorted(range(len(items)), key=lambda i: float(u[i]))
        for n, idx in enumerate(order):
            it = items[idx]
            is_fn = it.oracle.get("kind") == "python_fn"
            stop_seqs = ["\n\n"] if is_fn else ["\n"]
            item_budget = max_tokens if is_fn else min(max_tokens, 48)
            for temp in temps:
                comp = backend.complete(system, [Message("user", it.text)],
                                        max_tokens=item_budget, temperature=temp, stop=stop_seqs)
                scored = score_response(it, comp.text)
                rows.append({"item": it.item, "family": it.family, "arm": arm, "seed": seed,
                             "temperature": temp, "valid": bool(scored["valid"]),
                             "success": bool(scored["success"]), "artifact": artifact})
            if (n + 1) % 40 == 0:
                log(f"{arm} seed {seed:.4f}: {n + 1}/{len(items)} items")
    return rows


def canonicalize_shadow_decision(text: str, n_elements: int = 4) -> str:
    """Normalize a Jev response to its canonical parsed action `<OP>` or `<OP> <target>` for G4 shadow comparison."""
    raw = " ".join((text or "").strip().split())
    try:
        dec = parse_decision(text or "", SUITE_OPS, max(1, n_elements))
    except InvalidDecision:
        return f"INVALID:{raw[:80]}"
    if dec.target is not None:
        return f"{dec.op} {dec.target}"
    return dec.op


_SHADOW_WORKSPACES: tuple[tuple[str, str, str, str], ...] = (
    ("harness/policy", "check_porter_claim", "src/policy/claims.py", "tests/test_claims.py"),
    ("harness/journal", "rollback_bundle", "src/journal/store.py", "tests/test_journal.py"),
    ("atlas/overlay", "refresh_dirty_paths", "src/atlas/live_overlay.py", "tests/test_overlay.py"),
    ("soup/curator", "stage_lesson_card", "src/soup/curator.py", "tests/test_curator.py"),
    ("mind/router", "select_slot_lane", "src/mind/slot_queue.py", "tests/test_slot_queue.py"),
    ("console/diff", "format_unified_hunk", "src/console/diff_view.py", "tests/test_diff_view.py"),
)


def build_jev_shadow_goals(seed: float = 0.2718281828459045, count: int = 24) -> list[dict[str, Any]]:
    """Build deterministic unscored Jev controller shadow prompts (disjoint from Stage-2 suite) for G4."""
    rng = ChaosRNG(seed=seed)
    modes = ("edit", "verify", "done", "search")
    goals: list[dict[str, Any]] = []
    for idx in range(count):
        area, sym, impl_file, test_file = _SHADOW_WORKSPACES[idx % len(_SHADOW_WORKSPACES)]
        mode = modes[idx % len(modes)]
        decoy_a = f"src/{area.split('/')[0]}/cli_{idx:02d}.py"
        decoy_b = f"src/{area.split('/')[0]}/types_{idx:02d}.py"
        perm_u = rng.uniform(4)
        order = sorted(range(4), key=lambda i: float(perm_u[i]))
        base_files = [decoy_a, impl_file, decoy_b, test_file]
        shuffled = [base_files[o] for o in order]
        target_slot = shuffled.index(impl_file)

        if mode == "edit":
            lines = [
                f"  [{i}] file {p} ({'OPEN — contains `def ' + sym + '`' if i == target_slot else 'closed'})"
                for i, p in enumerate(shuffled)
            ]
            text = (
                f"GOAL: Update `{sym}` inside opened `{area}` module without modifying `{test_file}`.\n"
                f"LAST_VERIFY: FAIL\nELEMENTS:\n" + "\n".join(lines) + "\nDECIDE ONE OP:"
            )
            n_el = 4
        elif mode == "verify":
            lines = [
                f"  [{i}] file {p} ({'OPEN, modified' if i == target_slot else 'closed'})"
                for i, p in enumerate(shuffled)
            ]
            text = (
                f"GOAL: Run verification after patching `{sym}` in `{area}`.\n"
                f"HISTORY: OPEN {target_slot} -> EDIT {target_slot} (applied; verifier NOT run since edit)\n"
                f"LAST_VERIFY: STALE\nELEMENTS:\n" + "\n".join(lines) + "\nDECIDE ONE OP:"
            )
            n_el = 4
        elif mode == "done":
            lines = [
                f"  [{i}] file {p} ({'OPEN, clean' if i == target_slot else 'closed'})"
                for i, p in enumerate(shuffled)
            ]
            text = (
                f"GOAL: Finish `{sym}` update in `{area}` once tests are green.\n"
                f"HISTORY: OPEN {target_slot} -> EDIT {target_slot} -> RUN (exit 0, 18 passed)\n"
                f"LAST_VERIFY: PASS\nELEMENTS:\n" + "\n".join(lines) + "\nDECIDE ONE OP:"
            )
            n_el = 4
        else:
            lines = [f"  [{i}] file src/misc/unrelated_{idx}_{i}.py (closed)" for i in range(3)]
            text = (
                f"GOAL: Search the workspace for `{sym}` in `{area}`; none of the listed files define `{sym}`.\n"
                f"ELEMENTS:\n" + "\n".join(lines) + "\nDECIDE ONE OP:"
            )
            n_el = 3
        goals.append({"item": f"sh_{idx:02d}_{mode}", "text": text, "n_elements": n_el})
    return goals


def run_shadow(base_backend, tuned_backend, goals: list[dict], *, temperature: float = 0.1,
               system: str = SYSTEM, max_tokens: int = 48, canonicalize: bool = False) -> list[dict]:
    rows = []
    for g in goals:
        msg = [Message("user", str(g["text"]))]
        stop_seqs = ["\n"] if canonicalize else None
        b = base_backend.complete(system, msg, max_tokens=max_tokens, temperature=temperature, stop=stop_seqs).text
        t = tuned_backend.complete(system, msg, max_tokens=max_tokens, temperature=temperature, stop=stop_seqs).text
        if canonicalize:
            n_el = int(g.get("n_elements", 4))
            b_val = canonicalize_shadow_decision(b, n_el)
            t_val = canonicalize_shadow_decision(t, n_el)
        else:
            b_val = b.strip()
            t_val = t.strip()
        rows.append({"item": str(g["item"]), "base": b_val, "tuned": t_val})
    return rows
