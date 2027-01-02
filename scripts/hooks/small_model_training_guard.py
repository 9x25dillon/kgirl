#!/usr/bin/env python3
"""small-model-training-guard — advanced static analyzer for small-model training
and weight safety (targeted at shared 8 GB VRAM GPUs like RTX 2080 SUPER).

CRITICAL SAFETY GUARANTEE:
  - Pure Python 3 stdlib static analysis ONLY.
  - NEVER loads, unpickles, imports, or executes `.pt`, `.pth`, `.ckpt`, or `.bin` weights.
  - VRAM numbers are explicitly labeled as HEURISTIC estimates (not measured).

Capabilities:
  1. PreToolUse (Edit|Write|Bash) — Weight Supply-Chain Gate (blocks exit 2):
     - Blocks unsafe `torch.load(...)` without `weights_only=True` (or with `weights_only=False`)
     - Blocks `pickle.load`/`dill.load`/`joblib.load`/`cloudpickle.load` on weight artifacts
     - Blocks `trust_remote_code=True` unless `KGIRL_ALLOW_REMOTE_CODE=1`
  2. PostToolUse (Edit|Write) — Training Correctness + Heuristic VRAM Estimator (exit 0):
     - Parses literal hyperparameters (hidden_size, num_hidden_layers, vocab_size,
       num_parameters, micro_batch_size/batch_size, seq_len/max_seq_len, fp16/bf16/fp32,
       lora_r/r, load_in_4bit/load_in_8bit, optimizer, lr, weight_decay)
     - Estimates static weight + gradient + optimizer + rough activation VRAM in GiB
       and warns if > 7.2 GiB (headroom for 8 GB RTX 2080 SUPER) with concrete levers
     - AST checks:
       * backward_in_no_grad     (`loss.backward()` inside `torch.no_grad`/`inference_mode`)
       * double_softmax_ce       (`CrossEntropyLoss` fed `softmax`/`log_softmax` output)
       * fp16_without_scaler     (`fp16=True` or `float16` autocast without `GradScaler`)
       * missing_zero_grad       (`backward()` + `step()` with no `zero_grad`)
       * zero_grad_after_backward (`optimizer.zero_grad()` immediately after `backward()` before `step()`)
       * missing_grad_clip       (training loop with no `clip_grad_norm_` / `max_grad_norm`)
       * extreme_learning_rate   (lr > 5e-3 full FT, lr > 1e-2 LoRA, or lr < 1e-7)
       * norm_bias_weight_decay  (non-zero weight_decay with no bias/norm exclusion hint)
       * train_val_path_leakage  (identical file path literal assigned to train and val/eval)
       * unseeded_dataloader     (`DataLoader(..., shuffle=True)` without `generator=`/`worker_init_fn=`)
       * missing_eval_mode       (validation loop without `model.eval()` / `no_grad`)
       * unsafe_checkpoint_load  (reports line numbers even on PostToolUse)
  3. UserPromptSubmit — advisory checklist for training, LoRA/QLoRA, quantization, weights.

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

HOOK_NAME = "small_model_training_guard"
GPU_BUDGET_GIB = float(os.environ.get("KGIRL_GPU_VRAM_GIB", "8.0"))
GPU_SAFE_TARGET_GIB = GPU_BUDGET_GIB * 0.90  # leave ~10% headroom for allocator/display

WEIGHT_EXT_RE = re.compile(r"\.(?:pt|pth|ckpt|bin)(?:['\"\s]|$)", re.IGNORECASE)
TRAINING_PROMPT_RE = re.compile(
    r"\b(fine[\s-]?tun|lora|qlora|peft|sft|dpo|grpo|train(?:ing)?\s+loop|"
    r"model\s+weights|checkpoint|\.pth?|\.ckpt|safetensors|quantiz|grad(?:ient)?\s+accum|"
    r"gradient\s+checkpoint|learning\s+rate|adamw|small\s+model|distill)\b",
    re.IGNORECASE,
)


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


def const_val(node: ast.AST | None):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = const_val(node.operand)
        if isinstance(inner, (int, float)):
            return -inner
    return None


READ_ONLY_CMD_RE = re.compile(
    r"^\s*(?:grep|rg|git\s+(?:grep|log|diff|show|status)|ls|cat|head|tail|echo|printf|which|wc|find)\b"
)


def extract_added_patch_lines(patch_text: str) -> str:
    return "\n".join(ln[1:] for ln in patch_text.splitlines() if ln.startswith("+") and not ln.startswith("+++"))


def is_readonly_shell_command(cmd: str) -> bool:
    stripped = cmd.strip()
    if not READ_ONLY_CMD_RE.match(stripped):
        return False
    return not re.search(r"(?:>>?|<<|\|\s*(?:python3?|sh|bash|zsh|fish|tee|perl|ruby|node)\b)", stripped)


def extract_tool_text(tool_input: dict) -> str:
    parts: list[str] = []
    for key in ("command", "cmd", "content", "new_string", "new_source", "patch"):
        val = tool_input.get(key)
        if not isinstance(val, str):
            continue
        if key in ("command", "cmd") and "*** Begin Patch" not in val and is_readonly_shell_command(val):
            continue
        parts.append(extract_added_patch_lines(val) if (key == "patch" or "*** Begin Patch" in val) else val)
    edits = tool_input.get("edits")
    if isinstance(edits, list):
        for item in edits:
            if isinstance(item, dict):
                v = item.get("new_string") or item.get("content")
                if isinstance(v, str):
                    parts.append(v)
    return "\n".join(parts)


def check_unsafe_weight_loading_text(text: str) -> list[dict[str, object]]:
    """Fast regex + AST check for unsafe deserialization / remote code execution."""
    issues: list[dict[str, object]] = []
    allow_remote = os.environ.get("KGIRL_ALLOW_REMOTE_CODE") == "1"

    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None

    if tree is not None:
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            chain = call_name_chain(node.func)
            if chain.endswith("torch.load") or chain == "load":
                if chain == "torch.load":
                    wo = get_kwarg(node, "weights_only")
                    wo_val = const_val(wo)
                    if wo_val is not True:
                        issues.append({
                            "severity": "HIGH",
                            "rule": "unsafe_torch_load",
                            "line": node.lineno,
                            "message": (
                                "torch.load() without weights_only=True can execute arbitrary pickle code. "
                                "Inspect weights first and prefer safetensors or torch.load(..., weights_only=True)."
                            ),
                        })
            if chain in ("pickle.load", "pickle.loads", "dill.load", "dill.loads", "cloudpickle.load", "joblib.load"):
                call_src = ast.unparse(node) if hasattr(ast, "unparse") else chain
                if WEIGHT_EXT_RE.search(call_src) or "model" in call_src.lower() or "ckpt" in call_src.lower() or "weight" in call_src.lower():
                    issues.append({
                        "severity": "HIGH",
                        "rule": "unsafe_pickle_weights",
                        "line": node.lineno,
                        "message": f"`{chain}` on model/weight artifact can run arbitrary code; convert to safetensors.",
                    })
            if not allow_remote:
                trc = get_kwarg(node, "trust_remote_code")
                if const_val(trc) is True:
                    issues.append({
                        "severity": "HIGH",
                        "rule": "trust_remote_code",
                        "line": node.lineno,
                        "message": "trust_remote_code=True executes untrusted repo Python code. Inspect the model repo or set KGIRL_ALLOW_REMOTE_CODE=1 explicitly.",
                    })
    else:
        # Fallback regex for Bash commands or partial snippets
        for idx, raw in enumerate(text.splitlines(), start=1):
            if re.search(r"\btorch\.load\s*\(", raw) and "weights_only=True" not in raw:
                issues.append({
                    "severity": "HIGH",
                    "rule": "unsafe_torch_load",
                    "line": idx,
                    "message": "torch.load() without weights_only=True can execute arbitrary code; use safetensors or weights_only=True.",
                })
            if not allow_remote and re.search(r"\btrust_remote_code\s*=\s*True\b", raw):
                issues.append({
                    "severity": "HIGH",
                    "rule": "trust_remote_code",
                    "line": idx,
                    "message": "trust_remote_code=True executes untrusted repo code.",
                })
    return issues


def extract_hyperparams(tree: ast.AST | None, text: str) -> dict[str, object]:
    """Pull literal training hyperparameters from AST assignments/kwargs + simple YAML/JSON."""
    hp: dict[str, object] = {}
    keys_of_interest = {
        "hidden_size", "d_model", "num_hidden_layers", "n_layers", "vocab_size",
        "num_parameters", "params_m", "params_b",
        "batch_size", "micro_batch_size", "per_device_train_batch_size",
        "seq_len", "max_seq_len", "max_seq_length", "block_size",
        "gradient_accumulation_steps", "grad_accum",
        "lora_r", "r", "lr", "learning_rate", "weight_decay",
        "fp16", "bf16", "load_in_4bit", "load_in_8bit", "gradient_checkpointing",
        "optim", "optimizer",
    }

    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                k = node.targets[0].id.lower()
                if k in keys_of_interest:
                    v = const_val(node.value)
                    if v is not None:
                        hp[k] = v
            elif isinstance(node, ast.keyword) and node.arg:
                k = node.arg.lower()
                if k in keys_of_interest:
                    v = const_val(node.value)
                    if v is not None:
                        hp[k] = v
            elif isinstance(node, ast.Dict):
                for dk, dv in zip(node.keys, node.values):
                    kv = const_val(dk)
                    if isinstance(kv, str) and kv.lower() in keys_of_interest:
                        vv = const_val(dv)
                        if vv is not None:
                            hp[kv.lower()] = vv
    else:
        for line in text.splitlines():
            m = re.match(r"^\s*['\"]?([a-zA-Z_][a-zA-Z0-9_]*)['\"]?\s*[:=]\s*['\"]?([0-9eE._+-]+|true|false|True|False)['\"]?", line)
            if not m:
                continue
            k = m.group(1).lower()
            if k not in keys_of_interest:
                continue
            raw_v = m.group(2)
            if raw_v.lower() in ("true", "false"):
                hp[k] = raw_v.lower() == "true"
            else:
                try:
                    hp[k] = int(raw_v)
                except ValueError:
                    try:
                        hp[k] = float(raw_v)
                    except ValueError:
                        hp[k] = raw_v
    return hp


def estimate_vram_gib(hp: dict[str, object]) -> dict[str, object] | None:
    """Rough stdlib-only VRAM heuristic for transformer-class training.

    Always labeled as HEURISTIC (not measured).
    """
    params: float | None = None
    if isinstance(hp.get("num_parameters"), (int, float)):
        params = float(hp["num_parameters"])
    elif isinstance(hp.get("params_b"), (int, float)):
        params = float(hp["params_b"]) * 1e9
    elif isinstance(hp.get("params_m"), (int, float)):
        params = float(hp["params_m"]) * 1e6
    else:
        h = hp.get("hidden_size") or hp.get("d_model")
        layers = hp.get("num_hidden_layers") or hp.get("n_layers")
        vocab = hp.get("vocab_size") or 32000
        if isinstance(h, (int, float)) and isinstance(layers, (int, float)):
            # Rough dense decoder param count: 12 * L * h^2 + V * h
            params = 12.0 * float(layers) * (float(h) ** 2) + float(vocab) * float(h)

    if params is None or params <= 0:
        return None

    use_4bit = bool(hp.get("load_in_4bit"))
    use_8bit = bool(hp.get("load_in_8bit"))
    use_fp16 = bool(hp.get("fp16"))
    use_bf16 = bool(hp.get("bf16"))
    lora_r = hp.get("lora_r")
    if lora_r is None and isinstance(hp.get("r"), int) and int(hp["r"]) <= 256:
        lora_r = hp["r"]
    is_lora = isinstance(lora_r, (int, float)) and float(lora_r) > 0
    grad_ckpt = bool(hp.get("gradient_checkpointing"))
    optim_name = str(hp.get("optim") or hp.get("optimizer") or "adamw").lower()

    # Bytes per parameter for frozen/base weights
    if use_4bit:
        weight_bpp = 0.55  # 4-bit NF4 + scaling metadata heuristic
    elif use_8bit:
        weight_bpp = 1.1
    elif use_fp16 or use_bf16:
        weight_bpp = 2.0
    else:
        weight_bpp = 4.0

    # Trainable param fraction heuristic
    if is_lora:
        trainable_params = params * min(0.10, max(0.002, float(lora_r) / 1024.0))
    else:
        trainable_params = params

    # Gradients + optimizer bytes per trainable parameter
    grad_bpp = 2.0 if (use_fp16 or use_bf16) else 4.0
    if "8bit" in optim_name or "bnb" in optim_name:
        opt_bpp = 2.0
    elif "sgd" in optim_name or "adafactor" in optim_name:
        opt_bpp = 4.0
    else:
        # AdamW fp32 states (m, v) + master copy if mixed precision
        opt_bpp = 12.0 if (use_fp16 or use_bf16) else 8.0

    weights_bytes = params * weight_bpp
    grads_bytes = trainable_params * grad_bpp
    opt_bytes = trainable_params * opt_bpp

    # Activation heuristic: rough scaling with batch * seq_len * hidden * layers
    bs = float(hp.get("per_device_train_batch_size") or hp.get("micro_batch_size") or hp.get("batch_size") or 1)
    seq = float(hp.get("seq_len") or hp.get("max_seq_len") or hp.get("max_seq_length") or hp.get("block_size") or 512)
    h = float(hp.get("hidden_size") or hp.get("d_model") or max(256.0, (params / (12.0 * 16.0)) ** 0.5))
    layers = float(hp.get("num_hidden_layers") or hp.get("n_layers") or max(4.0, params / (12.0 * h * h)))
    act_factor = 4.0 if grad_ckpt else 18.0
    act_bytes = bs * seq * h * layers * act_factor * (2.0 if (use_fp16 or use_bf16) else 4.0)

    gib = 1024.0 ** 3
    cuda_overhead_gib = 0.6
    total_gib = (weights_bytes + grads_bytes + opt_bytes + act_bytes) / gib + cuda_overhead_gib

    return {
        "params_m": round(params / 1e6, 2),
        "weights_gib": round(weights_bytes / gib, 2),
        "grads_gib": round(grads_bytes / gib, 2),
        "opt_gib": round(opt_bytes / gib, 2),
        "act_gib": round(act_bytes / gib, 2),
        "total_gib_heuristic": round(total_gib, 2),
        "mode": ("QLoRA-4bit" if use_4bit else "LoRA" if is_lora else "full-FT"),
        "grad_ckpt": grad_ckpt,
        "exceeds_target": total_gib > GPU_SAFE_TARGET_GIB,
    }


def analyze_training_ast(source: str, rel_path: str) -> tuple[list[dict[str, object]], dict[str, object] | None]:
    findings: list[dict[str, object]] = check_unsafe_weight_loading_text(source)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        hp = extract_hyperparams(None, source)
        return findings, estimate_vram_gib(hp)

    hp = extract_hyperparams(tree, source)
    vram = estimate_vram_gib(hp)

    def add(severity: str, rule: str, line: int, msg: str) -> None:
        findings.append({"severity": severity, "rule": rule, "line": line, "message": msg})

    # Track calls and context
    has_backward = False
    has_zero_grad = False
    has_step = False
    has_grad_clip = False
    has_grad_scaler = False
    has_fp16 = bool(hp.get("fp16")) or ("float16" in source and "bfloat16" not in source)
    has_model_eval = False
    has_no_grad_block = False
    has_ce_loss = "CrossEntropyLoss" in source or "F.cross_entropy" in source
    has_norm_exclusion = bool(re.search(r"(bias|layernorm|layer_norm|rmsnorm|rms_norm|no_decay)", source, re.IGNORECASE))

    train_paths: set[str] = set()
    val_paths: set[str] = set()

    for node in ast.walk(tree):
        # 1. `backward()` inside `torch.no_grad()` or `torch.inference_mode()`
        if isinstance(node, ast.With):
            ctx_names = [call_name_chain(item.context_expr.func) if isinstance(item.context_expr, ast.Call) else call_name_chain(item.context_expr) for item in node.items]
            if any(c.endswith(("no_grad", "inference_mode")) for c in ctx_names):
                has_no_grad_block = True
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and call_name_chain(sub.func).endswith(".backward"):
                        add("HIGH", "backward_in_no_grad", sub.lineno, "`.backward()` called inside `no_grad()`/`inference_mode()`; gradients will not flow.")

        # 2. Function/statement ordering check inside loops/functions
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.For, ast.While)):
            stmts = node.body
            for idx, st in enumerate(stmts):
                st_text = ast.dump(st)
                if "attr='backward'" in st_text and idx + 1 < len(stmts):
                    nxt_text = ast.dump(stmts[idx + 1])
                    if "attr='zero_grad'" in nxt_text:
                        add("HIGH", "zero_grad_after_backward", stmts[idx + 1].lineno, "`zero_grad()` immediately follows `backward()` before `optimizer.step()` — wipes computed gradients.")

        # 3. Call inspection
        if isinstance(node, ast.Call):
            chain = call_name_chain(node.func)
            leaf = chain.split(".")[-1]
            if leaf == "backward":
                has_backward = True
            elif leaf == "zero_grad":
                has_zero_grad = True
            elif leaf == "step":
                has_step = True
            elif leaf in ("clip_grad_norm_", "clip_grad_value_"):
                has_grad_clip = True
            elif "GradScaler" in chain:
                has_grad_scaler = True
            elif leaf == "eval":
                has_model_eval = True

            # Unseeded DataLoader(shuffle=True)
            if leaf == "DataLoader":
                shuf = get_kwarg(node, "shuffle")
                if const_val(shuf) is True and get_kwarg(node, "generator") is None and get_kwarg(node, "worker_init_fn") is None:
                    add("MED", "unseeded_dataloader", node.lineno, "`DataLoader(shuffle=True)` lacks `generator=`/`worker_init_fn=`; batch order will vary across runs.")

            # Double softmax into CrossEntropyLoss
            if has_ce_loss and leaf in ("softmax", "log_softmax") and "loss" in ast.dump(node).lower():
                add("MED", "double_softmax_ce", node.lineno, "`CrossEntropyLoss` expects raw logits; avoid passing `softmax`/`log_softmax` outputs.")

        # 4. Train/val path leakage
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id.lower()
            val = const_val(node.value)
            if isinstance(val, str) and ("/" in val or val.endswith((".json", ".jsonl", ".csv", ".parquet", ".txt", ".pt"))):
                if "train" in name:
                    train_paths.add(val)
                elif any(t in name for t in ("val", "eval", "test", "holdout")):
                    val_paths.add(val)

    shared = sorted(train_paths & val_paths)
    for sp in shared:
        add("HIGH", "train_val_path_leakage", 0, f"Data path `{sp}` is assigned to both train and eval/val/test variables.")

    if has_backward and has_step and not has_zero_grad:
        add("HIGH", "missing_zero_grad", 0, "Training calls `backward()` and `step()` without `zero_grad(set_to_none=True)`.")
    if has_backward and not has_grad_clip and "max_grad_norm" not in source:
        add("INFO", "missing_grad_clip", 0, "No gradient clipping (`clip_grad_norm_` / `max_grad_norm`) found; helps stabilize small-model training.")
    if has_backward and has_fp16 and not has_grad_scaler:
        add("MED", "fp16_without_scaler", 0, "fp16 training detected without `GradScaler`; consider `GradScaler` or bf16 (if GPU supports it) to prevent underflow/NaN.")
    if has_no_grad_block and not has_model_eval and has_backward:
        add("MED", "missing_eval_mode", 0, "Training script uses `no_grad()` without `model.eval()` (dropout/norm layers stay in train mode).")

    # Learning rate & weight decay sanity checks
    lr_val = hp.get("lr") if hp.get("lr") is not None else hp.get("learning_rate")
    is_lora = bool(hp.get("lora_r") or hp.get("load_in_4bit") or "lora" in source.lower())
    if isinstance(lr_val, (int, float)):
        if lr_val < 1e-7:
            add("MED", "extreme_learning_rate", 0, f"Very small lr={lr_val:g}; model may barely move.")
        elif is_lora and lr_val > 1e-2:
            add("MED", "extreme_learning_rate", 0, f"High LoRA lr={lr_val:g}; typical small-model LoRA range is 1e-4 to 5e-4.")
        elif not is_lora and lr_val > 5e-3:
            add("MED", "extreme_learning_rate", 0, f"High full-FT lr={lr_val:g}; typical transformer FT range is 1e-5 to 5e-4.")

    wd_val = hp.get("weight_decay")
    if isinstance(wd_val, (int, float)) and wd_val > 0 and has_backward and not has_norm_exclusion:
        add("INFO", "norm_bias_weight_decay", 0, f"weight_decay={wd_val} without visible bias/LayerNorm/RMSNorm exclusion group.")

    # VRAM budget warning
    if vram and vram["exceeds_target"]:
        add(
            "MED",
            "vram_budget_warning",
            0,
            f"Heuristic peak VRAM ~{vram['total_gib_heuristic']} GiB exceeds {GPU_SAFE_TARGET_GIB:.1f} GiB target "
            f"for {GPU_BUDGET_GIB:.1f} GiB GPU ({vram['mode']}, ~{vram['params_m']}M params). "
            "Levers: gradient_checkpointing=True, halve micro_batch_size, 4-bit QLoRA, or 8-bit AdamW.",
        )

    order = {"HIGH": 0, "MED": 1, "INFO": 2}
    findings.sort(key=lambda f: (order.get(str(f["severity"]), 9), int(f["line"]), str(f["rule"])))
    return findings, vram


def handle_prompt(repo_root: Path, event: str, payload: dict) -> int:
    prompt = str(payload.get("prompt") or payload.get("user_prompt") or payload.get("message") or "")
    if TRAINING_PROMPT_RE.search(prompt):
        sys.stdout.write(
            "SMALL-MODEL TRAINING GUIDE:\n"
            f"  - Shared GPU headroom: check `ollama ps` before launching runs (target <= {GPU_SAFE_TARGET_GIB:.1f} GiB on {GPU_BUDGET_GIB:.1f} GiB VRAM).\n"
            "  - Weight safety: inspect `.pt`/`.pth`/`.ckpt` before loading; prefer `safetensors` or `torch.load(..., weights_only=True)`.\n"
            "  - Reproducibility: seed DataLoader & splits deterministically (ChaosRNG), separate train/eval paths, and track loss + unseen eval outputs.\n"
        )
        matched = True
    else:
        matched = False
    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "result": "allow",
        "advisory": matched,
        "reason": "Training prompt guidance checked.",
    })
    return 0


def handle_pre_tool(repo_root: Path, event: str, payload: dict) -> int:
    tool_name = str(payload.get("tool_name") or "Tool")
    tool_input = payload.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        tool_input = {}
    text = extract_tool_text(tool_input)
    issues = check_unsafe_weight_loading_text(text)
    if issues:
        first = issues[0]
        reason = f"Blocked by small_model_training_guard [{first['rule']}] (L{first['line']}): {first['message']}"
        sys.stderr.write(reason + "\n")
        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": event,
            "tool": tool_name,
            "result": "deny",
            "rule": str(first["rule"]),
            "reason": reason,
        })
        return 2
    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "tool": tool_name,
        "result": "allow",
        "reason": "No unsafe weight deserialization or trust_remote_code found.",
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
        if abs_p.is_file() and abs_p.suffix in (".py", ".yaml", ".yml", ".json", ".toml"):
            source = abs_p.read_text(encoding="utf-8", errors="replace")
    if not source:
        source = extract_tool_text(tool_input)

    if not source.strip():
        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": event,
            "file_path": raw_path,
            "result": "allow",
            "reason": "Empty content skipped.",
        })
        return 0

    is_ml_relevant = bool(re.search(
        r"\b(torch|transformers|peft|lora|qlora|AdamW|DataLoader|backward|CrossEntropyLoss|hidden_size|num_hidden_layers|learning_rate|safetensors)\b",
        source,
    ))
    if not is_ml_relevant:
        append_ledger(repo_root, {
            "hook": HOOK_NAME,
            "event": event,
            "file_path": raw_path,
            "result": "allow",
            "reason": "Non-training file skipped.",
        })
        return 0

    findings, vram = analyze_training_ast(source, raw_path)
    lines: list[str] = []
    if vram:
        lines.append(
            f"VRAM ESTIMATE [HEURISTIC, not measured] ({vram['mode']}, ~{vram['params_m']}M params): "
            f"total ~{vram['total_gib_heuristic']} GiB "
            f"(weights {vram['weights_gib']} + grads {vram['grads_gib']} + opt {vram['opt_gib']} + act {vram['act_gib']} + 0.6 CUDA)"
        )
    if findings:
        lines.append(f"TRAINING AUDIT [L0] ({raw_path or 'snippet'}): {len(findings)} finding(s)")
        for item in findings[:10]:
            loc = f"L{item['line']}" if item["line"] else "file"
            lines.append(f"  - [{item['severity']}] {item['rule']} ({loc}): {item['message']}")
    if lines:
        sys.stdout.write("\n".join(lines) + "\n")

    append_ledger(repo_root, {
        "hook": HOOK_NAME,
        "event": event,
        "file_path": raw_path,
        "finding_count": len(findings),
        "vram_gib_heuristic": vram["total_gib_heuristic"] if vram else None,
        "result": "allow",
        "reason": f"{len(findings)} training finding(s).",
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
