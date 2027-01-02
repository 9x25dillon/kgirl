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

kgirl is a coding assistant that runs on your own Linux computer. You ask for a change in plain words. It edits the code, runs your tests, shows you the diff and can undo it. It remembers what worked, and it can talk, write safety hooks for other coding agents, and train a small language model of its own.

It was built on one desktop with an 8 GB graphics card. Cloud models are optional.

## Install

You need Python 3.10 or newer and [Ollama](https://ollama.com).

1. Download every file from the [latest kgirl-unified release](https://github.com/9x25dillon/kgirl/releases) into an empty folder.
2. In that folder, run:

   ```bash
   chmod +x *.sh
   ./install.sh
   ```

3. Get the models:

   ```bash
   ollama pull qwen2.5-coder:7b       # writes code
   ollama pull qwen2.5-coder:1.5b     # makes quick decisions
   ollama pull nomic-embed-text       # finds things by meaning
   ```

On Arch this builds a package and installs it with pacman. On other Linux systems it installs in your home folder, without root. It starts no services and changes no other program's settings. Options, voice and uninstalling are covered in the [install guide](docs/INSTALL.md).

## Start here

Say what you want to do:

```bash
kgirl-unified morph "fix the failing login test"
kgirl-unified morph open 1
```

It offers the few tools that fit, and learns from the ones you open. Code changes opened this way are previews, so nothing is written to your project.

| Command | What it does |
|---|---|
| `kgirl-unified morph` | Finds the right tool for what you want to do ([guide](docs/MORPH.md)) |
| `kgirl-unified studio` | Opens the browser interface: chat, approvals, jobs and projects |
| `kgirl-unified tui` | Opens the same kind of workspace in a terminal |
| `kgirl-unified control` | Runs any module, starts or stops services, and sets what kgirl may do ([guide](docs/CONTROL.md)) |
| `kgirl-unified hooks` | Writes a safety hook from a sentence ([guide](docs/hookdept/README.md)) |
| `kgirl-unified voice` | Talks with you through Voicebox on your computer |
| `kgirl-unified doctor` | Checks your setup |

`kgirl-unified --help` lists the rest.

## Run it from source

```bash
git clone https://github.com/9x25dillon/kgirl.git
cd kgirl
python3 -m venv .venv
source .venv/bin/activate            # fish: source .venv/bin/activate.fish
pip install numpy rich textual
export PYTHONPATH=src                # fish: set -x PYTHONPATH src
python3 -m kgirl.unified --help
```

`python3 -m kgirl.unified` then works like `kgirl-unified`. `doctor` also checks optional parts, so a new setup will show some failures. Training the language model also needs PyTorch.

## Change code

```bash
# Ask for a change and have it tested
python3 -m kgirl.harness agent code "handle empty input in parse()" \
    -w . --files src/parse.py --verify "python3 -m pytest -q"

python3 -m kgirl.harness agent diff -w .      # see what changed
python3 -m kgirl.harness agent undo -w .      # take it back
```

Add `--stage` to try the change in a copy first. Claude Code, Antigravity, Codex and Qwen Code can share one kgirl through its background service, started with `python3 -m kgirl.harness daemon start`.

## Write a safety hook

A hook is a small script that a coding agent runs before or after it uses a tool. It can block a risky action or show a warning.

```bash
python3 -m kgirl.hookdept "block publishing packages to npm" \
    --block "npm publish" --allow "npm test" --out ~/kgirl-hooks
```

kgirl tests the hook on your examples before saving it. It never turns a hook on: it prints the settings for you to add. Eight ready-made hooks are in [`scripts/hooks`](scripts/hooks).

## The desktop companion

[`ui/comprehendor`](ui/comprehendor/README.md) is a second mouse cursor that turns into a face you can type or talk to. It answers with a model on your computer, finds kgirl tools for you, and changes shape with what you ask. It needs KDE Plasma and runs from this source folder. It isn't in the installer.

## What's inside

| Part | What it does |
|---|---|
| **Coding agent** | Makes guarded edits with an undo journal |
| **Atlas** | Indexes your repositories and shows what a change would affect |
| **Soup** | Stores lessons from past work |
| **Dual mind** | One small model, TA-ULS, learns between sessions. A supervisor tests each new version and decides whether to keep it |
| **Research modules** | Simulations and numerical checks, including `life`, `iwme`, `neutronics`, `nihiline`, `resonance` and `vessel` |

The full list is in [Capabilities](docs/CAPABILITIES.md), and the design is in [Architecture](ARCHITECTURE.md).

## Privacy and safety

- Code is edited by models on your computer unless you allow cloud models.
- If you have set an Anthropic API key, kgirl may send questions and code to Claude for reading and summarising. Set `KGIRL_LOCAL_ONLY=1` to prevent that.
- The safety checks catch mistakes. They don't protect you from hostile code.

[Privacy](docs/PRIVACY.md) lists what is stored and what can leave your computer.

## Known limits

- **Read the diff.** In early trials, 28–36% of changes that passed their tests still missed part of the request.
- **TA-ULS is a research model.** It doesn't write code well enough to replace the Ollama models.
- **Live voice is new.** Speaking and transcribing were tested with recordings, not with a live microphone.

## Evidence levels

Claims in the documentation carry a level, so you can tell a measurement from an idea.

| Level | Meaning |
|---|---|
| **L0** | Measured by code in this repository. You can rerun it. |
| **L1** | Shown on a small model, or worked out from measurements. |
| **L2** | A testable idea that hasn't been run at full scale. |
| **L3** | Speculation, kept apart from engineering claims. |

Results, failed experiments and the roadmap are in [Benchmarks](docs/BENCHMARKS.md).

## Development

From the source setup above:

```bash
python3 -m unittest discover -s tests/harness -t .    # the main suite, about two minutes
python3 -m unittest discover -s tests/unified -t .    # any other suite, by folder
```

## License

Copyright 2025–2027 9x25dillon and kgirl contributors. Licensed under the [Apache License 2.0](LICENSE).

Some files come from other projects and keep their own terms, listed in [THIRD_PARTY.md](THIRD_PARTY.md).
