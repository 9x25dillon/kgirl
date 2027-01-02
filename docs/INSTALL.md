# Installing kgirl-unified

Download every file from the [latest release](https://github.com/9x25dillon/kgirl/releases) into one empty folder, then:

```bash
chmod +x *.sh
./install.sh
```

Run these from that folder. Each script explains itself with `--help`, apart from `check.sh` and `uninstall.sh`, which take no options.

| Script | What it does |
|---|---|
| `./install.sh` | Arch: builds the package if needed and installs it with pacman, which asks before changing anything. Other Linux: installs in your home folder |
| `./install.sh --user` | Installs in your home folder on any Linux, without root |
| `./check.sh` | Checks that the installed commands work |
| `./install-voice.sh` | Optional: adds speech and transcription with [Voicebox](https://github.com/jamiepine/voicebox) |
| `./uninstall.sh` | Removes kgirl-unified. Your kgirl data, settings, models and Voicebox stay |

The installer checks every file against `SHA256SUMS` first and stops if one doesn't match. It doesn't start services, turn on hooks or change any agent's settings.

## What you need

- Python 3.10 or newer
- [Ollama](https://ollama.com) for chat and coding
- For the home-folder install, internet access to download NumPy, Rich and Textual. `--no-python-packages` skips them
- For voice: git, ffmpeg, Python 3.12 (or uv) and several GB of free space

Analysing data files also needs SQLModel, pandas and scikit-learn. On Arch these are optional packages, listed by pacman after installing.

## Voice

`install-voice.sh` puts Voicebox in `~/voicebox`. It stops if that folder already exists. It uses PyTorch 2.11 because newer versions have dropped a feature that the Kokoro voice needs.

```bash
./install-voice.sh
./install-voice.sh --start        # runs until you press Ctrl+C
kgirl-unified voice --help        # in another terminal
```

The Arch package also puts `check.sh` and `install-voice.sh` in `/usr/share/kgirl-unified`.

## Publishing on the AUR

`packages/aur` in the release folder holds the two files an AUR repository needs, `PKGBUILD` and `.SRCINFO`. Before pushing them:

1. Attach the source archive to the GitHub release named in `PKGBUILD`.
2. In an empty folder with only those two files, run `makepkg` to confirm that the download and checksum work.
