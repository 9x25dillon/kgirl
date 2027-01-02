# User control

`kgirl.control` is one place to run any part of kgirl, start or stop its services, and choose what it may do.

```bash
export PYTHONPATH=src                                # not needed for the installed package
python3 -m kgirl.control                             # services and settings at a glance
python3 -m kgirl.control modules                     # every runnable module
python3 -m kgirl.control run iwme -- verify --fast   # run one of them with your settings
python3 -m kgirl.control set local-only on           # keep everything on this computer
python3 -m kgirl.control stop nightly                # skip the nightly training run
```

## Settings

| Setting | What it controls |
|---|---|
| `local-only` | Use only models on this computer |
| `cloud-code`, `cloud-chat` | Let a cloud model write code or answer chats |
| `desktop` | Let chat open apps and control media |
| `sandbox` | Isolation for code kgirl writes: `auto`, `bwrap`, `netns` or `off` |
| `agent`, `agent-apply`, `agent-build` | What other coding agents may do through kgirl |
| `strict-claims` | Refuse edits when file claims cannot be checked |
| `metabolism` | Adjust effort to kgirl's recent results |
| `code-model`, `build-model`, `chat-model`, `quick-model` | Which Ollama model does each job |

kgirl asks before a change that gives it, a cloud provider or another agent more access. In a script, add `--yes`. Use `reset NAME` to go back to the default.

Settings are saved in `~/.config/kgirl/control.json`. They apply to modules you open with `run` and to the daemon when you start it with `start daemon`. They do not change:

- programs that are already running
- programs you open another way, such as `kgirl-studio`
- services managed by systemd, which have their own settings

A matching environment variable in your shell overrides the saved setting. `status` shows when that happens.

## Services

`start` and `stop` work on the daemon, `council`, `lanchat`, `lanchat-tunnel`, `judge`, `watch`, `nightly` and `backup`. A service that is not installed is shown as such.

- Stopping lasts until you start the service again or next log in. Services set to start at login will come back.
- Stopping the daemon interrupts every coding agent that is using it.
- The daemon runs from your installed `kgirl` if there is one. Otherwise it runs from this copy.

Hooks have their own guide: [Hook department](hookdept/README.md).
