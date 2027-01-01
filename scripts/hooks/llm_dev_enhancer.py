#!/usr/bin/env python3
"""llm-dev-enhancer — advanced LLM engineering static analyzer & prompt advisor.

Supports:
  - UserPromptSubmit: detects LLM engineering intents (RAG, evals, prompting,
    tool calling, structured output, context windows, local serving/Ollama,
    agent loops) and emits a compact, targeted engineering checklist.
  - PreToolUse (Edit|Write): blocks only hardcoded API-key-shaped literals
    (always redacts secret text). In strict mode (KGIRL_HOOK_STRICT=1), also
    blocks unseeded eval/benchmark sampling calls.
  - PostToolUse (Edit|Write): runs a deep Python AST analyzer across LLM
    client code (OpenAI, Anthropic, Ollama, LiteLLM, vLLM, httpx/requests)
    and reports line-numbered findings:
      * unbounded_generation   (missing max_tokens / max_new_tokens / num_predict)
      * prompt_injection_risk  (unsanitized f-string / + concat in system role)
      * missing_http_timeout   (requests/httpx/urllib calls without timeout=)
      * non_deterministic_eval (temperature > 0 or missing seed in eval/bench)
      * context_blowup_risk    (reading whole file / unbounded history into prompt)
      * brittle_json_parse     (json.loads on LLM response without try/schema)
      * missing_retry_backoff  (raw SDK/HTTP call inside loop with no retry/except)
      * credential_literal     (hardcoded key-like string; value NEVER printed)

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

HOOK_NAME = "llm_dev_enhancer"

LLM_CALL_ATTRS = frozenset({
    "create", "generate", "chat", "complete", "completions", "invoke", "ainvoke",
    "stream", "embed", "embeddings", "responses",
})
HTTP_CALL_ROOTS = frozenset({"requests", "httpx", "urllib"})
LLM_CLIENT_HINTS = re.compile(
    r"\b(openai|anthropic|ollama|litellm|vllm|transformers|langchain|llama_index|"
    r"chat\.completions|messages\.create|generate_content|/api/chat|/api/generate|"
    r"num_predict|max_tokens|system_prompt|tool_calls)\b",
    re.IGNORECASE,
)

# Credential literal detectors — matched values are NEVER logged or echoed.
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_key_literal", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_key_literal", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("hf_token_literal", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("github_token_literal", re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("google_key_literal", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
]

INTENT_GUIDES: list[tuple[str, re.Pattern[str], str]] = [
    (
        "eval",
        re.compile(r"\b(eval|evals|benchmark|ablation|score|rubric|harness|pass@k)\b", re.IGNORECASE),
        "EVAL RIGOR: pin unseen holdout drills, freeze seed/temperature=0 where supported, "
        "compare against a baseline, and read actual failing/passing outputs (pass-only gates miss silent errors).",
    ),
    (
        "rag",
        re.compile(r"\b(rag|retrieval|embedding|rerank|rrf|chunk|vector\s+search|bm25)\b", re.IGNORECASE),
        "RAG: measure recall@k before tweaking synthesis prompts; check chunk boundary overlap, "
        "metadata filters, and cite exact source spans so hallucinations are auditable.",
    ),
    (
        "structured_output",
        re.compile(r"\b(structured\s+output|json\s+mode|tool\s+call|function\s+call|schema|pydantic)\b", re.IGNORECASE),
        "STRUCTURED OUTPUT: constrain via JSON schema/grammar decoding when available, validate "
        "parsed args against strict types, and handle truncated/refused outputs explicitly.",
    ),
    (
        "prompting",
        re.compile(r"\b(system\s+prompt|prompt\s+engineer|prompt\s+injection|few[\s-]?shot|cot|chain[\s-]?of[\s-]?thought)\b", re.IGNORECASE),
        "PROMPTING: separate untrusted user/tool content from system instructions with clear delimiters, "
        "cap context size explicitly, and avoid interpolating raw external strings into system messages.",
    ),
    (
        "local_serving",
        re.compile(r"\b(ollama|llama\.cpp|kv[\s-]?cache|quantiz|gguf|context\s+length|num_ctx|vllm)\b", re.IGNORECASE),
        "LOCAL SERVING: check GPU headroom (`ollama ps`) before loading large models on shared 8 GB VRAM, "
        "set explicit num_ctx/max_tokens, and call `ollama stop` when finished.",
    ),
    (
        "agent_loop",
        re.compile(r"\b(agent\s+loop|react\s+loop|orchestrat|subagent|multi[\s-]?agent|tool\s+loop)\b", re.IGNORECASE),
        "AGENT LOOP: bound max steps/tokens/wall-clock, fail loudly on repeated identical tool errors, "
        "and log tool inputs/outcomes deterministically for post-mortem debugging.",
    ),
]


def ledger_path(repo_root: Path) -> Path:
    env_dir = os.environ.get("KGIRL_HOOK_LEDGER_DIR")
    if env_dir:
        return Path(env_dir) / "hook-ledger.jsonl"
    if (repo_root / ".kgirl").is_dir() or "kgirl" in repo_root.name.lower() or (repo_root / "sustain" / "invariants.yaml").is_file():
        return repo_root / ".kgirl" / "hook-ledger.jsonl"
    return Path.home() / ".local" / "state" / "kgirl-hooks" / "hook-ledger.jsonl"


def append_ledger(repo_root: Path, entry: dict) -> None:
    try:
        lp = ledger_path(repo_root)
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
    return "PostToolUse"


def scan_secret_literals(text: str) -> list[str]:
    found: list[str] = []
    for label, pat in SECRET_PATTERNS:
        if pat.search(text):
            found.append(label)
    return found


def call_name_chain(node: ast.AST) -> str:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def get_kwarg(call: ast.Call, name: str) -> ast.AST | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def analyze_python_ast(source: str, rel_path: str) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    is_eval_file = bool(re.search(r"(eval|bench|harness|score|verify)", rel_path, re.IGNORECASE))
    has_llm_context = bool(LLM_CLIENT_HINTS.search(source))

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return findings

    def add(severity: str, rule: str, line: int, msg: str) -> None:
        findings.append({
            "severity": severity,
            "rule": rule,
            "line": line,
            "message": msg,
        })

    # Track functions that enclose try/except blocks for retry/parse checks
    try_protected_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for child in ast.walk(node):
                if hasattr(child, "lineno"):
                    try_protected_lines.add(int(child.lineno))

    for node in ast.walk(tree):
        # 1. Prompt injection: f-string or + concatenation inside system role dict
        if isinstance(node, ast.Dict):
            keys_vals = list(zip(node.keys, node.values))
            is_system_msg = False
            content_node: ast.AST | None = None
            for k, v in keys_vals:
                if isinstance(k, ast.Constant) and k.value == "role":
                    if isinstance(v, ast.Constant) and v.value == "system":
                        is_system_msg = True
                if isinstance(k, ast.Constant) and k.value == "content":
                    content_node = v
            if is_system_msg and content_node is not None:
                if isinstance(content_node, ast.JoinedStr):
                    exprs = [p for p in content_node.values if isinstance(p, ast.FormattedValue)]
                    if exprs:
                        add(
                            "HIGH",
                            "prompt_injection_risk",
                            content_node.lineno,
                            "Interpolated f-string in system role message; separate untrusted data into user role or strict delimiters.",
                        )
                elif isinstance(content_node, ast.BinOp) and isinstance(content_node.op, ast.Add):
                    add(
                        "HIGH",
                        "prompt_injection_risk",
                        content_node.lineno,
                        "Dynamic string concatenation in system role message; keep system instructions static.",
                    )

        # 2. Whole-file read directly inside prompt/message/generate call
        if isinstance(node, ast.Call):
            chain = call_name_chain(node.func)
            leaf = chain.split(".")[-1] if chain else ""
            root = chain.split(".")[0] if chain else ""

            # HTTP timeout check
            if root in HTTP_CALL_ROOTS and leaf in ("get", "post", "put", "delete", "patch", "request", "urlopen"):
                if get_kwarg(node, "timeout") is None:
                    add(
                        "MED",
                        "missing_http_timeout",
                        node.lineno,
                        f"`{chain}(...)` has no explicit `timeout=`; stalled endpoints can hang agent loops.",
                    )

            # LLM generation call checks
            looks_like_llm = has_llm_context and (
                leaf in LLM_CALL_ATTRS
                and any(
                    seg in chain.lower()
                    for seg in ("client", "openai", "anthropic", "ollama", "chat", "completions", "messages", "llm", "model", "litellm")
                )
            )
            if looks_like_llm and leaf in ("create", "generate", "chat", "complete", "invoke"):
                # Unbounded generation check
                has_cap = any(
                    get_kwarg(node, cap) is not None
                    for cap in ("max_tokens", "max_completion_tokens", "max_new_tokens", "max_output_tokens", "num_predict")
                )
                options_kw = get_kwarg(node, "options")
                if isinstance(options_kw, ast.Dict):
                    opt_keys = {k.value for k in options_kw.keys if isinstance(k, ast.Constant)}
                    if opt_keys & {"num_predict", "max_tokens"}:
                        has_cap = True
                if not has_cap:
                    add(
                        "MED",
                        "unbounded_generation",
                        node.lineno,
                        f"`{chain}(...)` omits an output token cap (max_tokens / max_new_tokens / num_predict).",
                    )

                # Eval determinism check
                if is_eval_file:
                    temp_node = get_kwarg(node, "temperature")
                    seed_node = get_kwarg(node, "seed")
                    if isinstance(temp_node, ast.Constant) and isinstance(temp_node.value, (int, float)):
                        if temp_node.value > 0 and seed_node is None:
                            add(
                                "HIGH",
                                "non_deterministic_eval",
                                node.lineno,
                                f"Eval call uses temperature={temp_node.value} with no explicit seed; freeze seed or use temperature=0.",
                            )
                    elif temp_node is None and seed_node is None:
                        add(
                            "INFO",
                            "non_deterministic_eval",
                            node.lineno,
                            "Eval call omits explicit temperature/seed; document sampling variance across runs.",
                        )

                # Context blowup: inline `.read_text()` or `.read()` passed into messages/prompt
                for arg in list(node.args) + [kw.value for kw in node.keywords]:
                    for sub in ast.walk(arg):
                        if isinstance(sub, ast.Call):
                            sub_chain = call_name_chain(sub.func)
                            if sub_chain.endswith((".read_text", ".read")) and not sub.args:
                                add(
                                    "MED",
                                    "context_blowup_risk",
                                    sub.lineno,
                                    f"Full-file `{sub_chain}()` flows straight into `{chain}`; add truncation/chunking budget.",
                                )

                # Error handling check
                if node.lineno not in try_protected_lines:
                    add(
                        "INFO",
                        "missing_retry_backoff",
                        node.lineno,
                        f"`{chain}(...)` is outside a try/except block; add bounded retry/backoff for transient errors.",
                    )

            # Brittle JSON parse on likely LLM output
            if chain in ("json.loads", "loads") and has_llm_context and node.args:
                arg_src = ast.dump(node.args[0]).lower()
                if any(tok in arg_src for tok in ("content", "response", "resp", "output", "completion", "message", "reply")):
                    if node.lineno not in try_protected_lines:
                        add(
                            "MED",
                            "brittle_json_parse",
                            node.lineno,
                            "`json.loads(...)` on model output lacks try/except and schema validation.",
                        )

    # Deduplicate by (rule, line) deterministically
    seen: set[tuple[str, int]] = set()
    unique: list[dict[str, object]] = []
    for f in sorted(findings, key=lambda item: ({"HIGH": 0, "MED": 1, "INFO": 2}[str(item["severity"])], int(item["line"]), str(item["rule"]))):
        key = (str(f["rule"]), int(f["line"]))
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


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


def estimate_prompt_tokens_rough(text: str) -> int:
    # Heuristic ~4 chars/token (clearly labelled as heuristic, not tokenizer-exact).
    return max(1, (len(text) + 3) // 4) if text else 0


def handle_prompt(repo_root: Path, event: str, payload: dict) -> int:
    prompt = str(payload.get("prompt") or payload.get("user_prompt") or payload.get("message") or "")
    tips = [guide for _tag, pat, guide in INTENT_GUIDES if pat.search(prompt)]
    if tips:
        approx_tok = estimate_prompt_tokens_rough(prompt)
        out = [f"LLM DEV GUIDE (~{approx_tok} prompt tok, char/4 heuristic):"]
        for tip in tips[:3]:
            out.append(f"  - {tip}")
        sys.stdout.write("\n".join(out) + "\n")
    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "result": "allow",
        "tips_emitted": len(tips[:3]),
        "reason": "Prompt intent guidance evaluated.",
    })
    return 0


def handle_pre_tool(repo_root: Path, event: str, payload: dict) -> int:
    tool_name = str(payload.get("tool_name") or "Edit")
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        tool_input = {}
    text = extract_tool_text(tool_input)
    secret_hits = scan_secret_literals(text)
    if secret_hits:
        reason = (
            f"Blocked by llm_dev_enhancer: hardcoded credential pattern(s) detected in {tool_name}: "
            f"{', '.join(secret_hits)} (values redacted). Load secrets from environment/secret store instead."
        )
        sys.stderr.write(reason + "\n")
        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": event,
            "tool": tool_name,
            "findings": secret_hits,
            "result": "deny",
            "reason": reason,
        })
        return 2

    if os.environ.get("KGIRL_HOOK_STRICT") == "1":
        raw_path = str(tool_input.get("file_path") or tool_input.get("path") or "")
        if raw_path.endswith(".py"):
            findings = analyze_python_ast(text, raw_path)
            high_eval = [f for f in findings if f["severity"] == "HIGH" and f["rule"] == "non_deterministic_eval"]
            if high_eval:
                reason = f"Strict mode block (llm_dev_enhancer): {high_eval[0]['message']} (line {high_eval[0]['line']})"
                sys.stderr.write(reason + "\n")
                append_ledger(repo_root, {
                    "hook": HOOK_NAME,
                    "event": event,
                    "file_path": raw_path,
                    "result": "deny",
                    "reason": reason,
                })
                return 2

    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "tool": tool_name,
        "result": "allow",
        "reason": "No credential literal or strict-mode violation found.",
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

    findings = analyze_python_ast(source, raw_path) if (raw_path.endswith(".py") or "import " in source) else []
    secret_hits = scan_secret_literals(source)
    for label in secret_hits:
        findings.insert(0, {
            "severity": "HIGH",
            "rule": label,
            "line": 0,
            "message": "Hardcoded credential-shaped literal detected (value redacted); move to env var.",
        })

    if findings:
        lines = [f"LLM DEV AUDIT [L0] ({raw_path or 'snippet'}): {len(findings)} finding(s)"]
        for item in findings[:8]:
            loc = f"L{item['line']}" if item["line"] else "file"
            lines.append(f"  - [{item['severity']}] {item['rule']} ({loc}): {item['message']}")
        if len(findings) > 8:
            lines.append(f"  - ... and {len(findings) - 8} more finding(s)")
        sys.stdout.write("\n".join(lines) + "\n")

    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "file_path": raw_path,
        "finding_count": len(findings),
        "rules": [str(f["rule"]) for f in findings[:12]],
        "result": "allow",
        "reason": f"{len(findings)} LLM engineering finding(s).",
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
