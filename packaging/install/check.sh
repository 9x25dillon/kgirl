#!/usr/bin/env bash
# Check an installed kgirl-unified. Reads only; the one file it writes is a temporary portal page.
set -uo pipefail
bad=0
try() {                                # try "what it shows" command...
  local label=$1 out; shift
  if out=$("$@" 2>&1); then echo "OK    $label"; else echo "FAIL  $label: $(tail -n 1 <<<"$out")"; bad=1; fi
}
note() { echo "note  $*"; }

command -v kgirl-unified >/dev/null || { echo "FAIL  kgirl-unified isn't on your PATH"; exit 1; }
tmp=$(mktemp -d); trap 'rm -rf -- "$tmp"' EXIT
try "command starts" kgirl-unified --version
try "components listed" kgirl-unified list --json
try "settings and modules" kgirl-unified control modules
try "tool suggestions" env XDG_STATE_HOME="$tmp" kgirl-unified morph "check my setup"
try "hook writer" kgirl-unified hooks --help
try "offline portal" kgirl-unified portal --no-open --out "$tmp/index.html"
try "voice command" kgirl-unified voice --help

if curl -sf -m 3 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then note "Ollama is running"
else note "Ollama isn't running; chat and coding need it"; fi
if curl -sf -m 3 http://127.0.0.1:17493/health >/dev/null 2>&1; then note "Voicebox is running"
else note "Voicebox isn't running; only voice needs it"; fi
exit "$bad"
