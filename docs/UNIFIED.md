# kgirl-unified

## Start everything

`kgirl-unified up` starts the local models, the voice, the coding service, the Studio and the desktop companion.
`kgirl-unified down` stops what it started. Parts that were already running are left alone and named.
`kgirl-unified models` shows the models, graphics memory and the last training run. `kgirl-unified models use NAME`
switches the model that answers the companion, and `models use large` goes back.

With `kgirl-qwen4.service` installed, the 35B model answers and fills an 8 GB graphics card. It pauses at 02:25 for
nightly training and returns afterwards. Set `KGIRL_LARGE=0` to leave it off. `KGIRL_VOICE_THINK=0` makes its answers
quicker by skipping its thinking step.

The companion asks before it changes files or runs a command you said aloud. Commands that only look, such as
`docker ps`, run without a question.

## The coding expert

`up` also starts a small coding model (Qwen2.5-Coder 1.5B) on the processor, so it runs beside the large one. At 03:20 each night it
trains on fresh practice tasks and the edits you accepted, then sits the same 240-question exam as the version in use. The large
model judges the result. **Nothing that passes is used until you say so.** Every attempt is kept with its scores.
Each lesson builds on the best-scoring attempt so far, even one you haven't switched on. An attempt that failed a check is used only with
`expert use NAME --anyway`. The fifth check limits how many decisions may change, so the first version always fails it
if the model it replaces was poor.

- `kgirl-unified expert status` shows each night's result.
- `kgirl-unified expert use night-001` (or `newest`, or `base`) swaps the trained part while the model keeps running. Or say
  “use adapter night 1”.
- `kgirl-unified expert night --minutes 15` trains now. It pauses the large model while it needs the graphics card.

The practice tasks are the same kind as the exam, so a high score shows it learned that kind of task, not coding in general.

`scripts/dual/ablate_expert.py` switches off each part of a model in turn, measures what that costs, and can write a copy
without the least needed parts to train again. It needs the training environment; its first lines show how to run it.

## Changes to hooks, instructions and settings

kgirl can draft these and only you can apply them. `kgirl-unified proposals refresh FILE.md` drafts an up-to-date section on the running
models, `proposals draft FILE what should change` asks the model for an edit, and `proposals apply N` shows the exact diff and waits for you to type
APPROVED. It refuses to apply from an agent's shell, or if the file changed since. `proposals undo N` puts the old one back.

## Talk to kgirl

From the app folder, run `python3 scripts/kgirl_unified.py voice`.
Press Enter to start recording, speak, then press Enter again to stop.
Wait for the spoken reply. Type q and press Enter at the next prompt to exit.
The last four exchanges stay in memory during the session. Speech is chat only.
It cannot run commands. Avoid speaking sensitive information.

Use the default PipeWire microphone and speaker with pw-record, pw-play and pactl.
Start Voicebox on localhost port 17493 with cloud disabled, Whisper Base and
Kokoro Heart installed. Local Ollama on port 11434 needs llama3.2:3b.
If Voicebox reports the missing torch.jit.script error, a separate CPU worker
uses the installed ~/voicebox/backend/venv and cached Kokoro files offline.
The first reply and fallback synthesis can take several seconds.

For a microphone check, run `python3 scripts/kgirl_unified.py voice --transcribe-only`.
For file input, append `--input question.wav --output reply.wav --no-play` to
the voice command. Use a new output name. Temporary recordings are removed
after each turn. Voicebox manages its own service history.

Single local coordinator, read-only status dashboard, and offline presentation portal connecting the kgirl ecosystem (`kgirl`, `kgirl-studio`, `kgirl-flotensuation`, `kgirl-dual`, and safety/research packages).

## Commands

```sh
kgirl-unified status            # Read-only status across services, launchers, manifest, and backup drives
kgirl-unified status --json     # Machine-readable snapshot
kgirl-unified list              # Registered modules, engines, safety layers, and companions
kgirl-unified portal --no-open  # Render the offline Presentation Portal HTML
kgirl-unified studio            # Open Nexus Studio web console (:8770)
kgirl-unified flotensuation     # Launch FLoTENSUATION retro-RGB dual-mind TUI
kgirl-unified tui               # Launch kgirl terminal UI
kgirl-unified doctor            # Run kgirl doctor diagnostics
kgirl-unified dual status       # Inspect Dual-Mind ledger/status
```

## Use from the source checkout

Use `python3 scripts/kgirl_unified.py` in place of `kgirl-unified` for all commands.
The same launcher works with kgirl_run in the app workspace. Run it with
`--help` to list commands. Optional programs still require their own dependencies.

- `verify DIRECTORY` streams SHA-256 over the listed files and checks the manifest is covered.
  It returns zero only for VERIFIED. MISSING means no directory, UNCHECKED means no
  checksum list, and FAILED means unreadable, malformed or mismatched data.
  A match checks listed bytes only. It cannot establish authorship or detect omitted files.
- `portal` writes a private snapshot to `$XDG_STATE_HOME/kgirl-unified/presentation/index.html`
  (default under `~/.local/state`). Use `--out page.html` to choose another path.
  Folders sealed with SHA256SUMS are protected. Keep personal inventory pages local.
- `hooks --help` describes the hook writer. The Arch package stores eight inactive scripts
  under `/usr/share/kgirl-unified/hooks`. Review them before enabling any.
- `release` stages a new source bundle in `release-local` inside the source tree.
  `release --arch` also builds and inspects a local Arch package using makepkg and namcap.
  Run only in a trusted checkout with reviewed packaging files. No installs or uploads.
  The generated PKGBUILD pins the archive checksum. The recipe in packaging/arch is a template.
  For a local build, dependency checks are skipped. Use a clean Arch environment before publishing.

Use `kgirl-unified morph --help` to see how to choose tools for a task. See [MORPH.md](MORPH.md).

## Local permissions

Use `kgirl-unified control modules` to list available integrations. See [CONTROL.md](CONTROL.md).
Workspace and desktop tools screen protected filenames and block privileged commands
and recursive or forced removal before approval. An allowlist cannot waive these checks.
The API no longer loads dotenv configuration automatically. Use isolated operating-system
accounts or a sandbox when executing untrusted programs. Argument checks cannot constrain
arbitrary code inside an interpreter, plugin or external executable.

## Privacy boundary

`src/kgirl/unified/` contains no personal paths, disk UUIDs, tokens, or confidential project data. Machine-specific inventories and backup targets are read at runtime from `COLLECTION/MANIFEST.json` or environment variables:

- `KGIRL_HOME` — state directory (default: `~/.kgirl`)
- `FLOTENSUATION_HOME` — ecosystem home (default: `~/fLOTENSUATION`)
- `KGIRL_COLLECTION_DIR` — collection/archive folder (default: `$FLOTENSUATION_HOME/COLLECTION-2027-01-01`)
- `KGIRL_BACKUP_SSD1`, `KGIRL_BACKUP_SSD2`, `KGIRL_BACKUP_HDD` — optional backup destination overrides
