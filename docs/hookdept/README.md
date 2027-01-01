# Hook department

`kgirl.hookdept` writes hooks for coding agents. You describe the hook in a sentence, a local model fills in a short list of rules, and a fixed template turns the rules into a script.

The model never writes code. It only supplies patterns and messages, so a poor answer gives you a hook that fails its test, not one that runs something unexpected.

## Write a hook

```bash
export PYTHONPATH=src
python3 -m kgirl.hookdept "block publishing packages to npm or PyPI" \
    --block "npm publish" --block "twine upload dist/*" \
    --allow "npm test" --allow "pip install twine" \
    --out ~/kgirl-hooks
```

Give your own `--block`, `--warn` and `--allow` examples whenever you can. Without them, the model picks the examples it is tested on, so a pass means less. kgirl tries up to three times and saves nothing if the hook still fails.

By default the examples are shell commands. Use `--field path` for file names or `--field content` for text being written:

```bash
python3 -m kgirl.hookdept "warn about leftover debug printing in Python" \
    --field content --warn 'print("here", x)' --allow 'log.info("ready")'
```

Without `--out`, the script is only printed.

## Turn it on

kgirl never does this for you. After saving, it prints a settings block. Read the script, then add the block to your agent's hook settings. kgirl refuses to save into `.claude`, `.codex`, `.git` and similar folders, and never overwrites a file.

## Choose the writer

| Option | Writer |
|---|---|
| `--writer kgirl` | The model kgirl uses for building, normally `qwen2.5-coder:7b`. This is the default. |
| `--writer tauls` | Your active TA-ULS weights, or the ones you name with `--weights`. |
| `--spec rules.json` | No model. You write the rules yourself. |

TA-ULS cannot do this yet. Tested on 2027-01-01, the active weights read 64 tokens at a time, which is less than the instructions, and returned no usable rules. The option is there for larger weights trained for the job.

## Rules file

```json
{
  "name": "no_npm_publish",
  "description": "Refuse npm publish",
  "event": "PreToolUse",
  "rules": [{"field": "command", "pattern": "\\bnpm\\s+publish\\b", "action": "block", "message": "Publish by hand."}],
  "examples": [{"field": "command", "text": "npm publish", "expect": "block"},
               {"field": "command", "text": "npm test", "expect": "allow"}]
}
```

- `event`: `PreToolUse` can stop an action. `PostToolUse` runs after it, so `block` only reports the problem.
- `field`: `command`, `path` or `content`.
- `only_paths`: optional pattern that limits a `content` rule to some files.

## Limits

- Hooks match text. Someone trying to get around one can, so treat them as a guard against mistakes.
- If a hook hits an error, it allows the action.
- Patterns that match everything or could run for a very long time are refused. That second check is a simple one.

## Ready-made hooks

These are in [`scripts/hooks`](../../scripts/hooks). They use only the Python standard library, allow the action if they hit an error, and keep a log of decisions.

| Hook | Purpose |
|---|---|
| `protected_file_guard.py` | Blocks edits to protected files such as `.env` and CI workflows |
| `codex_lifecycle_defaults.py` | Blocks destructive shell and git commands |
| `chaos_seed_provenance.py` | Blocks random number sources other than kgirl's own |
| `small_model_training_guard.py` | Blocks unsafe weight loading and checks training commands |
| `llm_dev_enhancer.py` | Blocks API keys written into code, and gives advice on LLM work |
| `risk_gate_and_evidence_tag.py` | Flags edits that remove guards, empty functions or drop tests |
| `evolutionary_ml_agency.py` | Gives advice on evolutionary search experiments |
| `vllm_internals_guard.py` | Gives a reminder about vLLM's hook support |

Before using them in another project, read them first. Several enforce rules that only make sense for kgirl.
