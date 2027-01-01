# Sessions that adapt to you

`kgirl.morph` lets you say what you want to do. It offers the few kgirl tools that fit, sets up the session to match, and gets better at guessing from what you open.

```bash
export PYTHONPATH=src                       # not needed for the installed package
python3 -m kgirl.morph                      # asks what you want to do, and keeps going until you finish
python3 -m kgirl.morph "fix the login test" # start with a request
python3 -m kgirl.morph help                 # every command
```

## How it changes

- **For each request:** it shows one to five tools, fewer when it is more certain. If nothing fits, it offers general starting points and says it isn't sure.
- **During a session:** after you open a tool, the list is rearranged around what you usually open next.
- **For your computer:** a tool that needs something you haven't installed is listed last and marked "not ready".
- **Over time:** opening a tool teaches it what you mean by those words. After 24 choices it starts to evolve, which means searching for a better way to rank tools. It keeps a new version only if that version clearly does better on your newest choices, which are held back from the search.

## What it can't change

It changes only its own ranking. It does not edit code, install anything, start services or change your saved settings.

Your wording can tighten a session but never loosen it. "Private", "offline" or "no cloud" limits that session to models on this computer. "Read only" or "just look" turns off desktop control and file changes by other agents. Neither one makes the tools you open read-only.

Code changes are previews: nothing is written to your project. Every launch goes through [`kgirl control`](CONTROL.md) and its checks.

## You stay in charge

| Command | What it does |
|---|---|
| `tools` | List every tool it can offer |
| `pin NAME`, `hide NAME` | Always or never offer a tool (`unpin` and `unhide` reverse it) |
| `teach NAME "when I say this" -- MODULE ARGS` | Add your own tool |
| `status` | Show what it learned and how it ranks tools |
| `evolve`, `undo` | Try to improve now, or go back a version |
| `learning off` | Stop learning |
| `forget --yes` | Delete everything it learned, including pins and taught tools |

## What it stores

Everything is in `~/.local/state/kgirl/morph`, readable only by your account.

- For up to 300 choices: the date, the tool, and the plain words of the request. Words with digits or symbols are left out.
- The full text of your current request, until you finish the session or make another request.
- Nothing is learned from a session you call private.

Matching by meaning uses `nomic-embed-text` in Ollama on this computer. Without it, matching uses words only.

## How well it works

Measured on 2027-01-01 with 23 tools. The 92 held-out requests were written by `qwen2.5:7b` from the tool titles and were not used for tuning. They are in `tests/morph/heldout_requests.json`.

| Matching | Right tool first | Right tool shown |
|---|---|---|
| Words only | 67% | 82% |
| Words and meaning | 84% | 96% |

Evolving was tested only with simulated users, each making 60 choices before evolving and 60 after. The score is 1 when the right tool is first and alone.

| Simulated user | Score without evolving | Score after evolving | New version kept |
|---|---|---|---|
| Uses words in their own way | 0.33 | 0.94 | 12 of 12 |
| Already well served | 0.90 | 0.90 | 0 of 12 |
| Picks at random | 0.07 | 0.07 | 1 of 12 |

Simulated users repeat the same requests, so expect smaller gains from real use.
