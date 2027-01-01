# The desktop companion

A second mouse cursor that follows yours and turns into a face you can type or talk to. Its shape changes with what you ask.

## Start it

You need KDE Plasma on Wayland, PySide6, and [Ollama](https://ollama.com) with `qwen2.5:7b`.

```bash
SECOND_KGIRL_CODE=/path/to/kgirl ./second/second.py
./second/second.py --leave        # ask it to go
./second/second.py --uninstall    # remove it and everything it kept
```

`SECOND_KGIRL_CODE` is your copy of this repository. You don't need it if kgirl-unified is installed.

## Things to try

- "kgirl, help me check my setup", then "open number 1"
- "what is morph in kgirl"
- "what can you do"

## What it can do on your computer

It reads, writes, moves or deletes a file, runs a command, or opens a program only when your words ask for that. It refuses administrator commands and files that hold secrets.

The microphone is off until you touch its face to say yes. Speech recognition uses `pywhispercpp` on your computer. It can speak if [Voicebox](https://github.com/jamiepine/voicebox) is running there, and it ignores the microphone while it talks.

What it keeps is in `~/.local/share/second`, readable only by your account and not encrypted.

## The map

`./open` shows a map of kgirl's parts in Chromium. `python3 gather.py ../..` rebuilds it.

## Tests

```bash
cd second && QT_QPA_PLATFORM=offscreen python3 -m unittest
```

The companion has been tested on hidden desktops with recorded speech, not yet with a live microphone. The [rehearsal scripts](rehearse/README.md) contain paths from the author's computer, so edit those before running them.
