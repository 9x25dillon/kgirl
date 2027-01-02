#!/usr/bin/env python3
"""evolutionary-ml-agency — advanced static analyzer & experimental-rigor coach
for evolutionary algorithms, genetic programming, neuroevolution, CMA-ES,
NSGA-II/Pareto multi-objective search, MAP-Elites / quality-diversity, and PBT.

Capabilities:
  1. UserPromptSubmit — Algorithmic Agency Guide:
     Detects evolutionary ML / search / optimization intent and emits focused
     design reminders (baseline vs random search, diversity maintenance,
     Pareto vs weighted sums, unseen holdout fitness evaluation, seed variance).
  2. PreToolUse (Edit|Write) — Strict-mode integrity check:
     In strict mode (`KGIRL_HOOK_STRICT=1`), blocks crossover/mutation edits
     that blatantly mutate parent genomes in-place without copy or lack any
     termination budget. Default mode is advisory (exit 0).
  3. PostToolUse (Edit|Write) — Deep Python AST Algorithmic Auditor:
     Flags concrete evolutionary ML failure modes:
       * missing_elitism_or_hof   (generational loop with no elite/best_fitness tracking)
       * missing_diversity_mech   (no tournament/crowding/novelty/archive/restart/adaptive rate)
       * unbounded_evolution_loop (while True / huge range with no max_evals/patience/stagnation)
       * parent_aliasing_mutation (crossover/mutate assigns onto parent parameter without copy)
       * naive_scalarization      (multi-objective weighted sum `w1*a + w2*b` in fitness func)
       * fitness_eval_leakage     (same split/path referenced for fitness search and final test)
       * missing_lineage_tracking (no parent/genome id or generation logging for auditability)
       * missing_baseline_plan    (no PLAN.md/hypothesis check nearby when writing evo runners)
     Records touched evolutionary modules in `.kgirl/evo-session-state.json`.
  4. OnStop / Stop — Session Evolutionary-Rigor Summary (advisory exit 0):
     Summarizes which evolutionary files were edited and remaining open algorithmic
     risks (e.g., unseen holdout check, seed variance, baseline comparison).

Python 3 stdlib only. Deterministic. Zero random/secrets imports. Fail-open on error.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HOOK_NAME = "evolutionary_ml_agency"

EVO_PROMPT_RE = re.compile(
    r"\b(evolutionary|genetic\s+algorithm|genetic\s+programming|neuroevol|"
    r"cma[\s-]?es|nsga[\s-]?ii?|pareto|map[\s-]?elites|quality[\s-]?diversity|"
    r"population[\s-]?based|crossover|mutation\s+rate|elitism|hall[\s-]?of[\s-]?fame|"
    r"fitness\s+function|multi[\s-]?objective|hyperparameter\s+search|es\s+loop|pbt)\b",
    re.IGNORECASE,
)

EVO_CODE_RE = re.compile(
    r"\b(fitness|population|crossover|mutate|mutation|elitism|hall_of_fame|"
    r"generation|offspring|parent[s]?|tournament|crowding|pareto|nsga|"
    r"map_elites|cma|genome|individual|chromosome)\b",
    re.IGNORECASE,
)

DIVERSITY_TOKENS = (
    "crowding", "novelty", "archive", "map_elites", "diversity", "entropy",
    "niching", "speciat", "sharing", "restart", "immigra", "adaptive",
    "temperature", "boltzmann", "epsilon", "tournament", "rank_select", "nsga",
)
ELITISM_TOKENS = (
    "elite", "elitism", "hall_of_fame", "hof", "best_ind", "best_genome",
    "best_fitness", "best_score", "champion", "top_k", "archive", "incumbent",
)
BUDGET_TOKENS = (
    "max_eval", "max_gen", "max_iter", "budget", "patience", "stagnation",
    "early_stop", "deadline", "timeout", "max_steps", "num_generations",
)
LINEAGE_TOKENS = (
    "parent_id", "lineage", "genome_id", "ind_id", "generation", "gen_idx",
    "ancestry", "history", "ledger", "record", "origin",
)


def kgirl_dir(repo_root: Path) -> Path:
    env_dir = os.environ.get("KGIRL_HOOK_LEDGER_DIR")
    if env_dir:
        return Path(env_dir)
    if (repo_root / ".kgirl").is_dir() or "kgirl" in repo_root.name.lower() or (repo_root / "sustain" / "invariants.yaml").is_file():
        return repo_root / ".kgirl"
    return Path.home() / ".local" / "state" / "kgirl-hooks"


def append_ledger(repo_root: Path, entry: dict) -> None:
    try:
        lp = kgirl_dir(repo_root) / "hook-ledger.jsonl"
        lp.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "evidence_level": "L0",
            **entry,
        }
        with lp.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        pass


def state_path(repo_root: Path) -> Path:
    return kgirl_dir(repo_root) / "evo-session-state.json"


def update_session_state(repo_root: Path, rel_path: str, rules: list[str]) -> dict:
    sp = state_path(repo_root)
    state: dict = {"files": {}}
    if sp.is_file():
        try:
            loaded = json.loads(sp.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("files"), dict):
                state = loaded
        except (OSError, json.JSONDecodeError):
            pass
    state["files"][rel_path] = sorted(set(rules))
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    try:
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError:
        pass
    return state


def load_payload() -> dict:
    raw = sys.stdin.read()
    if not raw.strip():
        return {}
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def find_repo_root(payload: dict) -> Path:
    cwd = payload.get("cwd")
    start = Path(cwd) if isinstance(cwd, str) and cwd else Path.cwd()
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    return start


def infer_event(payload: dict) -> str:
    explicit = payload.get("hook_event_name") or payload.get("event")
    if isinstance(explicit, str) and explicit:
        return explicit
    if "prompt" in payload or "user_prompt" in payload:
        return "UserPromptSubmit"
    if "tool_name" in payload or "tool_input" in payload:
        return "PostToolUse"
    return "OnStop"


def extract_added_patch_lines(patch_text: str) -> str:
    return "\n".join(ln[1:] for ln in patch_text.splitlines() if ln.startswith("+") and not ln.startswith("+++"))


def extract_tool_text(tool_input: dict) -> str:
    parts: list[str] = []
    for key in ("content", "new_string", "new_source", "patch"):
        val = tool_input.get(key)
        if isinstance(val, str):
            parts.append(extract_added_patch_lines(val) if (key == "patch" or "*** Begin Patch" in val) else val)
    edits = tool_input.get("edits")
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict):
                v = item.get("new_string") or item.get("content")
                if isinstance(v, str):
                    parts.append(v)
    return "\n".join(parts)


def const_val(node: ast.AST | None):
    if isinstance(node, ast.Constant):
        return node.value
    return None


def analyze_evo_ast(source: str, repo_root: Path, rel_path: str) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    lower_src = source.lower()

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return findings

    def add(severity: str, rule: str, line: int, msg: str) -> None:
        findings.append({"severity": severity, "rule": rule, "line": line, "message": msg})

    # Track global signals across the module
    has_evo_loop = False
    has_unbounded_loop = False
    has_elitism = any(tok in lower_src for tok in ELITISM_TOKENS)
    has_diversity = any(tok in lower_src for tok in DIVERSITY_TOKENS)
    has_budget = any(tok in lower_src for tok in BUDGET_TOKENS)
    has_lineage = any(tok in lower_src for tok in LINEAGE_TOKENS)

    fitness_paths: set[str] = set()
    test_paths: set[str] = set()

    for node in ast.walk(tree):
        # 1. Inspect generational/evolutionary loops
        if isinstance(node, ast.For):
            target_dump = ast.dump(node.target).lower()
            iter_dump = ast.dump(node.iter).lower()
            body_dump = ast.dump(node).lower()
            if any(k in target_dump for k in ("gen", "epoch", "iter", "step")) and any(
                k in body_dump for k in ("population", "offspring", "mutate", "crossover", "fitness")
            ):
                has_evo_loop = True
                # Large fixed range without stagnation break
                if "range" in iter_dump and "break" not in body_dump and not any(t in body_dump for t in ("patience", "stagnation", "early_stop")):
                    add(
                        "INFO",
                        "no_stagnation_cutoff",
                        node.lineno,
                        "Generational loop has no stagnation/patience early exit; add plateau detection to save eval budget.",
                    )

        elif isinstance(node, ast.While):
            body_dump = ast.dump(node).lower()
            if any(k in body_dump for k in ("population", "offspring", "mutate", "fitness")):
                has_evo_loop = True
                if isinstance(node.test, ast.Constant) and node.test.value is True:
                    if not has_budget or "break" not in body_dump:
                        has_unbounded_loop = True
                        add(
                            "HIGH",
                            "unbounded_evolution_loop",
                            node.lineno,
                            "`while True` evolutionary loop lacks an explicit eval budget / stagnation break.",
                        )

        # 2. Inspect functions: parent aliasing, multi-objective scalarization, eval leakage
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_name = node.name.lower()
            param_names = {a.arg for a in node.args.args}
            fn_src = ast.unparse(node) if hasattr(ast, "unparse") else ""
            fn_lower = fn_src.lower()

            # Parent-aliasing check inside crossover / mutate
            if any(k in fn_name for k in ("crossover", "mutate", "recombine", "breed")):
                parent_params = {p for p in param_names if any(tok in p.lower() for tok in ("parent", "ind", "genome", "chrom", "p1", "p2", "a", "b"))}
                has_copy = any(tok in fn_lower for tok in ("copy(", "deepcopy(", "clone(", "replace(", "list(", "dict("))
                if parent_params and not has_copy:
                    mutated_lines: list[int] = []
                    for sub in ast.walk(node):
                        if isinstance(sub, (ast.Assign, ast.AugAssign)):
                            targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                            for tgt in targets:
                                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in parent_params:
                                    mutated_lines.append(sub.lineno)
                                elif isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id in parent_params:
                                    mutated_lines.append(sub.lineno)
                    if mutated_lines:
                        add(
                            "HIGH",
                            "parent_aliasing_mutation",
                            mutated_lines[0],
                            f"`{node.name}` mutates parent parameter in-place without copying — can corrupt elites/hall-of-fame.",
                        )

            # Multi-objective naive scalarization in fitness functions
            if any(k in fn_name for k in ("fitness", "score", "objective", "reward")):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Return) and isinstance(sub.value, ast.BinOp) and isinstance(sub.value.op, (ast.Add, ast.Sub)):
                        left_mul = isinstance(sub.value.left, ast.BinOp) and isinstance(sub.value.left.op, ast.Mult)
                        right_mul = isinstance(sub.value.right, ast.BinOp) and isinstance(sub.value.right.op, ast.Mult)
                        if left_mul and right_mul:
                            add(
                                "MED",
                                "naive_scalarization",
                                sub.lineno,
                                f"`{node.name}` returns a fixed weighted sum; verify scale normalization or consider Pareto dominance (NSGA-II) / epsilon-constraint.",
                            )
                            break

        # 3. Data split leakage heuristic between fitness evaluation & final test
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            vname = node.targets[0].id.lower()
            val = const_val(node.value)
            if isinstance(val, str) and ("/" in val or val.endswith((".json", ".jsonl", ".csv", ".parquet", ".txt"))):
                if any(k in vname for k in ("fitness", "search", "train", "evolve")):
                    fitness_paths.add(val)
                elif any(k in vname for k in ("test", "holdout", "unseen", "final_eval")):
                    test_paths.add(val)

    for shared in sorted(fitness_paths & test_paths):
        add(
            "HIGH",
            "fitness_eval_leakage",
            0,
            f"Path `{shared}` is used for both fitness search and final test/holdout — high risk of evolutionary overfitting.",
        )

    if has_evo_loop and not has_elitism:
        add(
            "MED",
            "missing_elitism_or_hof",
            0,
            "Evolutionary loop shows no elitism / hall-of-fame tracking; best solutions can be lost between generations.",
        )
    if has_evo_loop and not has_diversity:
        add(
            "MED",
            "missing_diversity_mech",
            0,
            "No diversity maintenance mechanism detected (tournament/crowding/novelty archive/restarts/adaptive mutation); watch for premature convergence.",
        )
    if has_evo_loop and not has_budget and not has_unbounded_loop:
        add(
            "INFO",
            "missing_eval_budget",
            0,
            "Consider defining an explicit `max_evals` / wall-clock budget for fair comparison against a random-search baseline.",
        )
    if has_evo_loop and not has_lineage:
        add(
            "INFO",
            "missing_lineage_tracking",
            0,
            "No genome/parent lineage IDs or generation ledger found; adding lineage makes evolutionary regressions traceable.",
        )

    # Check whether an experiment plan (PLAN.md) exists when writing an evo runner
    if has_evo_loop and rel_path:
        parent_dir = (repo_root / rel_path).parent
        if not ((parent_dir / "PLAN.md").is_file() or (repo_root / "PLAN.md").is_file()):
            add(
                "INFO",
                "missing_baseline_plan",
                0,
                "No `PLAN.md` found; write the hypothesis, baseline (e.g. random search), unseen eval bar, and stop rule before running trials.",
            )

    order = {"HIGH": 0, "MED": 1, "INFO": 2}
    findings.sort(key=lambda f: (order.get(str(f["severity"]), 9), int(f["line"]), str(f["rule"])))
    return findings


def handle_prompt(repo_root: Path, event: str, payload: dict) -> int:
    prompt = str(payload.get("prompt") or payload.get("user_prompt") or payload.get("message") or "")
    matched = bool(EVO_PROMPT_RE.search(prompt))
    if matched:
        sys.stdout.write(
            "EVOLUTIONARY ML AGENCY GUIDE:\n"
            "  - Pre-register bar in PLAN.md: beat a seeded random-search baseline on UNSEEN holdout drills (not just the fitness verifier).\n"
            "  - Protect elites (copy genomes before mutating!) and track diversity/entropy so populations don't collapse early.\n"
            "  - For multi-objective fitness, check Pareto dominance / NSGA-II before relying on hand-tuned weighted sums.\n"
            "  - Report multi-seed variance with ChaosRNG seeds + lineage IDs; never generalize from a single lucky run.\n"
        )
    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "result": "allow",
        "advisory": matched,
        "reason": "Evolutionary ML prompt guide checked.",
    })
    return 0


def handle_pre_tool(repo_root: Path, event: str, payload: dict) -> int:
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        tool_input = {}
    raw_path = str(tool_input.get("file_path") or tool_input.get("path") or "")
    text = extract_tool_text(tool_input)
    strict = os.environ.get("KGIRL_HOOK_STRICT") == "1"

    if strict and EVO_CODE_RE.search(text):
        findings = analyze_evo_ast(text, repo_root, raw_path)
        critical = [f for f in findings if f["severity"] == "HIGH" and f["rule"] in ("parent_aliasing_mutation", "fitness_eval_leakage", "unbounded_evolution_loop")]
        if critical:
            first = critical[0]
            reason = f"Strict mode block (evolutionary_ml_agency) [{first['rule']}] (L{first['line']}): {first['message']}"
            sys.stderr.write(reason + "\n")
            append_ledger(repo_root, {
                "hook": HOOK_NAME,
                "event": event,
                "file_path": raw_path,
                "rule": str(first["rule"]),
                "result": "deny",
                "reason": reason,
            })
            return 2

    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "file_path": raw_path,
        "result": "allow",
        "reason": "PreToolUse evolutionary check passed.",
    })
    return 0


def handle_post_tool(repo_root: Path, event: str, payload: dict) -> int:
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        tool_input = {}
    raw_path = str(tool_input.get("file_path") or tool_input.get("path") or "")
    source = ""
    if raw_path:
        p = Path(raw_path)
        abs_p = p if p.is_absolute() else (repo_root / p)
        if abs_p.is_file() and abs_p.suffix == ".py":
            source = abs_p.read_text(encoding="utf-8", errors="replace")
    if not source:
        source = extract_tool_text(tool_input)

    if len(EVO_CODE_RE.findall(source)) < 2:
        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": event,
            "file_path": raw_path,
            "result": "allow",
            "reason": "File not identified as evolutionary ML code.",
        })
        return 0

    findings = analyze_evo_ast(source, repo_root, raw_path)
    rules = [str(f["rule"]) for f in findings]
    update_session_state(repo_root, raw_path or "<snippet>", rules)

    if findings:
        lines = [f"EVO ML AUDIT [L0] ({raw_path or 'snippet'}): {len(findings)} finding(s)"]
        for item in findings[:10]:
            loc = f"L{item['line']}" if item["line"] else "file"
            lines.append(f"  - [{item['severity']}] {item['rule']} ({loc}): {item['message']}")
        sys.stdout.write("\n".join(lines) + "\n")

    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "file_path": raw_path,
        "finding_count": len(findings),
        "rules": rules[:12],
        "result": "allow",
        "reason": f"{len(findings)} evolutionary ML finding(s).",
    })
    return 0


def handle_stop(repo_root: Path, event: str) -> int:
    sp = state_path(repo_root)
    if not sp.is_file():
        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": event,
            "result": "allow",
            "reason": "No evolutionary ML files touched in session.",
        })
        return 0

    try:
        state = json.loads(sp.read_text(encoding="utf-8"))
        files = state.get("files", {}) if isinstance(state, dict) else {}
    except (OSError, json.JSONDecodeError):
        files = {}

    if files:
        lines = [f"EVO SESSION SUMMARY [L0]: {len(files)} evolutionary module(s) edited."]
        for fname, rules in sorted(files.items()):
            tag = ", ".join(rules) if rules else "clean"
            lines.append(f"  - {fname}: {tag}")
        lines.append("  Next rigor step: compare against a seeded random-search baseline on unseen holdouts across multiple ChaosRNG seeds.")
        sys.stdout.write("\n".join(lines) + "\n")

    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "modules_tracked": len(files),
        "result": "allow",
        "reason": "Evolutionary session summary emitted.",
    })
    return 0


def main() -> int:
    repo_root = Path.cwd()
    try:
        payload = load_payload()
        repo_root = find_repo_root(payload)
        event = infer_event(payload)
        if event == "UserPromptSubmit":
            return handle_prompt(repo_root, event, payload)
        if event == "PreToolUse":
            return handle_pre_tool(repo_root, event, payload)
        if event in ("OnStop", "Stop"):
            return handle_stop(repo_root, event)
        return handle_post_tool(repo_root, event, payload)
    except Exception as exc:  # fail-open per hook contract
        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": "unknown",
            "result": "allow",
            "error": f"{type(exc).__name__}: {exc}",
            "reason": "Hook error; failed open (exit 0).",
        })
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
