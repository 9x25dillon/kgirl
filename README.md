---
license: apache-2.0
tags:
- local-first
- autonomous-coding
- ollama
- dual-mind
- ta-uls
- lora
- self-improvement
- evidence-gated
- qwen
---

# kgirl

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)

kgirl is a coding assistant and model lab that runs on your own computer. It edits code, remembers what worked, and trains its own small language model, TA-ULS. It was built on one desktop with an 8 GB graphics card. Cloud models are optional.

## Start with kgirl-unified

To install it, download a release and run `./install.sh`. See [Installing kgirl-unified](docs/INSTALL.md).

From this source folder, run these commands with Python 3.10 or newer.
No model is needed to list components or inspect a local bundle.

```sh
python3 scripts/kgirl_unified.py list
python3 scripts/kgirl_unified.py status
python3 scripts/kgirl_unified.py portal --no-open
PYTHONPATH=src python3 -m kgirl.morph "what you want to do"
python3 scripts/kgirl_unified.py control
python3 scripts/kgirl_unified.py hooks --help
```

`kgirl.morph` offers the tools that fit what you ask for and learns from what you open. See [Sessions that adapt to you](docs/MORPH.md).

`control` opens any module, starts or stops services, and sets what kgirl may do, such as using only local models. See the [control guide](docs/CONTROL.md).

The [unified guide](docs/UNIFIED.md) covers backup verification and local packaging.
Guarded edits have an undo journal. Check the diff before accepting changes.

## What is in it

| Part | What it does |
|---|---|
| **Coding agent** | Edits a project from a plain request, runs your tests and lets you undo. Claude Code, Antigravity, Codex and Qwen Code can share it over MCP. |
| **Nexus Studio** | The browser interface for chat, approvals, jobs and project views. There is a terminal interface too. |
| **Atlas and Soup** | Atlas indexes your repositories and shows what a change would affect. Soup stores lessons, and new ones wait for review. |
| **Dual mind** | Mind A is the TA-ULS model that learns between sessions. Mind B is the supervisor that tests it and decides whether to keep the result. |
| **Hook department** | Turns a sentence such as "block publishing to npm" into a tested safety hook for your coding agents. |
| **Research modules** | Numerical simulations and checks: `life`, `iwme`, `neutronics`, `nihiline`, `resonance` and `vessel`. |

The full list, with the code path and guide for each part, is in [Capabilities](docs/CAPABILITIES.md).

## Quick start

You need Python 3.10 or newer, `git`, `ripgrep` and [Ollama](https://ollama.com).

```bash
git clone https://github.com/9x25dillon/kgirl.git
cd kgirl
python3 -m venv .venv
source .venv/bin/activate            # fish: source .venv/bin/activate.fish
pip install -r requirements.txt

ollama pull qwen2.5-coder:7b         # writes code
ollama pull qwen2.5-coder:1.5b       # makes quick decisions
ollama pull nomic-embed-text         # powers search

export PYTHONPATH=src                # fish: set -x PYTHONPATH src
python3 -m kgirl.harness doctor      # checks your setup and changes nothing
```

Then open the interface:

```bash
python3 -m kgirl.studio --open       # browser, on port 8770
python3 -m kgirl.harness ui          # terminal; needs `pip install textual`
```

## Everyday commands

```bash
# Ask for a change, look at it, and undo it if you don't like it
python3 -m kgirl.harness agent code "handle empty input in parse()" -w . --files src/parse.py
python3 -m kgirl.harness agent diff -w .
python3 -m kgirl.harness agent undo -w . --steps 1

# Share one kgirl between several coding agents
python3 -m kgirl.harness daemon start

# See the state of the learning model
python3 -m kgirl.dual status
```

## Hooks

A hook is a small script your coding agent runs before or after it uses a tool. It can stop a risky action or show a warning.

Eight ready-made hooks are in [`scripts/hooks`](scripts/hooks). They protect important files, stop destructive commands and check model-training code. To write your own:

```bash
python3 -m kgirl.hookdept "block publishing packages to npm" \
    --block "npm publish" --allow "npm test" --out ~/kgirl-hooks
```

kgirl tests the hook on your examples before saving it. It never turns a hook on: it prints the settings for you to add. See the [hook guide](docs/hookdept/README.md).

## Privacy

Coding runs on local models unless you allow cloud models. If you have set an Anthropic API key, kgirl may use Claude for reading and summarising tasks. Set `KGIRL_LOCAL_ONLY=1` to keep everything on your machine. Details are in [Privacy](docs/PRIVACY.md).

The safety checks catch mistakes. They are not a security boundary against hostile code.

## Evidence levels

Claims in the documentation carry a level, so you can tell a measurement from an idea.

| Level | Meaning |
|---|---|
| **L0** | Measured by code in this repository. You can rerun it. |
| **L1** | Shown on a small model, or worked out from measurements. |
| **L2** | A testable idea. The test exists but has not been run at full scale. |
| **L3** | Speculation, kept apart from engineering claims. |

Results, failed experiments and the roadmap are in [Benchmarks](docs/BENCHMARKS.md).

## Known limits

- Passing tests does not prove a change is right. In early trials, 28–36% of changes that passed their tests still missed part of the request. Read the diff.
- TA-ULS is a research model. It does not write code well enough to replace the Ollama models.
- Qwen4 defaults to `~/Qwen4`. In fish, use `set -gx KGIRL_QWEN4_ROOT /path/to/Qwen4` to select another directory.

## Development

```bash
python3 scripts/smoke/check_all.py                             # the main offline checks
PYTHONPATH=src python3 -m unittest discover -s tests/hookdept -t .   # one suite
```

The design is described in [Architecture](ARCHITECTURE.md).

## License

Copyright 2025–2027 9x25dillon and kgirl contributors. Licensed under the [Apache License 2.0](LICENSE).

Some files come from other projects and keep their own terms. They are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
