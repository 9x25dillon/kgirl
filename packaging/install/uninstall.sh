#!/usr/bin/env bash
# Remove what install.sh added. Your kgirl data, settings, models and Voicebox stay.
set -euo pipefail
data=${XDG_DATA_HOME:-$HOME/.local/share}
mark=.installed-by-kgirl-unified
found=0

if [ -f "$data/kgirl-unified/$mark" ]; then
  rm -rf -- "$data/kgirl-unified"
  rm -f -- "$data/applications/kgirl-unified.desktop" "$data/icons/hicolor/256x256/apps/kgirl-unified.png"
  found=1
fi
if grep -qs "$mark" "$HOME/.local/bin/kgirl-unified"; then rm -f -- "$HOME/.local/bin/kgirl-unified"; found=1; fi
if [ "$found" = 1 ]; then echo "Removed the copy in your home folder."; fi

if command -v pacman >/dev/null && pacman -Qq kgirl-unified >/dev/null 2>&1; then
  found=1
  if [ "$(id -u)" = 0 ]; then pacman -R kgirl-unified; else sudo pacman -R kgirl-unified; fi
fi
[ "$found" = 1 ] || echo "kgirl-unified isn't installed."
echo "Kept: ~/.kgirl, ~/.config/kgirl and ~/.local/state/kgirl."
