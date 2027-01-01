#!/usr/bin/env bash
# Optional: set up Voicebox (speech and transcription on this computer) for `kgirl-unified voice`.
# Downloads about 3 GB. Runs on the CPU, so the GPU stays free for language models.
set -euo pipefail

commit=3448b18eb769349bf64a1e54737aa368a1446678
torch=2.11.0       # newer PyTorch has no torch.jit.script, which Kokoro's text pipeline needs
folder=$HOME/voicebox
python=$folder/backend/venv/bin/python

usage() { echo "Usage: ./install-voice.sh [--start]   install Voicebox in ~/voicebox, or start it"; }
fail() { echo "install-voice: $*" >&2; exit 1; }

start() {
  [ -x "$python" ] || fail "Voicebox isn't installed yet; run this without --start"
  cd -- "$folder"
  exec "$python" -m backend.main --host 127.0.0.1 --port 17493 --data-dir "$folder/data"
}

case "${1:-}" in
  "") ;;
  --start) start ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

[ ! -e "$folder" ] || fail "$folder already exists, so nothing was changed. Use --start to run it"
command -v git >/dev/null || fail "git is needed"
command -v ffmpeg >/dev/null || fail "ffmpeg is needed"
if command -v uv >/dev/null; then uv python install 3.12; py=$(uv python find 3.12)
elif command -v python3.12 >/dev/null; then py=$(command -v python3.12)
else fail "Python 3.12 is needed (install it, or install uv)"; fi

git init -q "$folder"
git -C "$folder" fetch -q --depth 1 https://github.com/jamiepine/voicebox.git "$commit"
git -C "$folder" checkout -q FETCH_HEAD
"$py" -m venv "$folder/backend/venv"
pip=("$python" -m pip install --quiet --disable-pip-version-check)
"${pip[@]}" "torch==$torch" "torchaudio==$torch" --index-url https://download.pytorch.org/whl/cpu
printf 'torch==%s\ntorchaudio==%s\n' "$torch" "$torch" >"$folder/backend/venv/pins.txt"
"${pip[@]}" -c "$folder/backend/venv/pins.txt" -r "$folder/backend/requirements.txt"
"${pip[@]}" --no-deps -r "$folder/backend/requirements-nodeps.txt"
"${pip[@]}" -c "$folder/backend/venv/pins.txt" git+https://github.com/QwenLM/Qwen3-TTS.git
"$python" -c 'import torch, kokoro; torch.jit.script' || fail "the speech engine doesn't load"

echo "Installed. Start it with ./install-voice.sh --start, then run: kgirl-unified voice --help"
echo "The first use downloads the Kokoro and Whisper models (about 600 MB)."
