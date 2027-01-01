#!/usr/bin/env bash
# Install kgirl-unified from this release folder. Arch: installs the package, building it if needed. Elsewhere, or with --user: installs
# for your account only, without root. Nothing is started, and no agent, hook or setting is changed.
set -euo pipefail

usage() {
  cat <<'TXT'
Usage: ./install.sh [--user] [--no-python-packages]

  --user                 install in your home folder, even on Arch
  --no-python-packages   with --user, don't create a Python environment (you provide NumPy)
TXT
}

user=0 packages=1
for arg in "$@"; do
  case "$arg" in
    --user) user=1 ;;
    --no-python-packages) packages=0 ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

fail() { echo "install: $*" >&2; exit 1; }

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$here"
[ -f SHA256SUMS ] || fail "run this from a kgirl-unified release folder (SHA256SUMS is missing)"
sha256sum --check --quiet --strict SHA256SUMS || fail "a file doesn't match its checksum; nothing was installed"
echo "Checksums match."

shopt -s nullglob
if [ "$user" = 0 ] && command -v pacman >/dev/null; then
  package=(kgirl-unified-*.pkg.tar.zst)
  if [ "${#package[@]}" = 0 ]; then
    [ "$(id -u)" != 0 ] || fail "building the package needs a normal account; run this without sudo"
    command -v makepkg >/dev/null || fail "building the package needs base-devel; or use --user"
    makepkg --syncdeps --install --clean             # builds from the archive here; pacman asks first
    echo "Installed. Try: kgirl-unified status"
    exit 0
  fi
  [ "${#package[@]}" = 1 ] || fail "expected one Arch package here; use --user to install from source"
  as_root=()
  [ "$(id -u)" = 0 ] || as_root=(sudo)
  "${as_root[@]}" pacman -U -- "${package[0]}"        # pacman shows the details and asks first
  echo "Installed. Try: kgirl-unified status"
  exit 0
fi

[ "$(id -u)" != 0 ] || fail "--user is for your own account; run it without sudo"
command -v python3 >/dev/null || fail "Python 3.10 or newer is needed"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || fail "Python 3.10 or newer is needed"
source=(kgirl-unified-*.tar.gz)
[ "${#source[@]}" = 1 ] || fail "expected one source archive here"

data=${XDG_DATA_HOME:-$HOME/.local/share}
target=$data/kgirl-unified
bin=$HOME/.local/bin/kgirl-unified
mark=.installed-by-kgirl-unified
if [ -e "$target" ] && [ ! -f "$target/$mark" ]; then fail "$target exists and wasn't made by this installer"; fi
if { [ -e "$bin" ] || [ -L "$bin" ]; } && ! grep -qs "$mark" "$bin"; then
  fail "$bin exists and wasn't made by this installer"
fi

mkdir -p "$data" "$HOME/.local/bin"
new=$(mktemp -d "$data/.kgirl-unified-new.XXXXXX")
trap 'rm -rf -- "$new"' EXIT
tar -xzf "${source[0]}" -C "$new" --strip-components=1 --no-same-owner
touch "$new/$mark"

if [ "$packages" = 1 ]; then
  echo "Setting up Python packages (NumPy, Rich, Textual)..."
  python3 -m venv --system-site-packages "$new/venv" || fail "Python's venv module is missing (Debian: python3-venv)"
  "$new/venv/bin/python" -m pip install --quiet --disable-pip-version-check numpy rich textual
fi

# The environment works after this move because it is only ever started through its python link.
old=
if [ -e "$target" ]; then old=$(mktemp -d "$data/.kgirl-unified-old.XXXXXX"); mv -- "$target" "$old/"; fi
mv -- "$new" "$target"
chmod 755 "$target"
[ -z "$old" ] || rm -rf -- "$old"

cat >"$bin" <<SH
#!/usr/bin/env bash
# $mark
root=$(printf %q "$target")
python=\$root/venv/bin/python
[ -x "\$python" ] || python=python3
export PYTHONPATH="\$root/src\${PYTHONPATH:+:\$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
exec "\$python" -m kgirl.unified "\$@"
SH
chmod 755 "$bin"
install -Dm644 "$target/packaging/arch/kgirl-studio.png" "$data/icons/hicolor/256x256/apps/kgirl-unified.png"
mkdir -p "$data/applications"
sed "s|^Exec=kgirl-unified|Exec=\"$bin\"|" "$target/packaging/arch/kgirl-unified.desktop" \
  >"$data/applications/kgirl-unified.desktop"

"$bin" --version
echo "Installed in your home folder. Try: kgirl-unified status"
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) echo "Add $HOME/.local/bin to your PATH first." ;; esac
