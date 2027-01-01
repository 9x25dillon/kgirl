"""Stage a new local kgirl-unified source release. Never edits an existing bundle."""
import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .portal import render_portal_html
from .verification import verify_collection

ROOT = Path(__file__).resolve().parents[3]

NAME = f"kgirl-unified-{__version__}"
RELEASE = ROOT / "release-local"
OUT = RELEASE / f"{NAME}-6-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
SOURCE = NAME + ".tar.gz"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def write(name, value):
    target = OUT / name
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(value)


def build_arch():
    """Run the reviewed local recipe without installing packages or downloading sources."""
    with tempfile.TemporaryDirectory(dir=RELEASE) as scratch:
        env = dict(os.environ, HOME=scratch, TMPDIR=scratch, BUILDDIR=scratch,
                   PKGDEST=str(OUT), SRCDEST=str(OUT), XDG_CACHE_HOME=scratch,
                   XDG_CONFIG_HOME=scratch, GNUPGHOME=scratch + "/gpg")
        def run(*args):
            proc = subprocess.run(args, check=False, cwd=OUT, env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(proc.stdout[-1500:])
            return proc.stdout

        write(".SRCINFO", run("/usr/bin/makepkg", "--printsrcinfo"))
        run("/usr/bin/makepkg", "--nodeps", "--nocheck")
        package = next(OUT.glob("*.pkg.tar.zst"), None)
        if not package:
            raise RuntimeError("Missing Arch package")
        report = run("/usr/bin/namcap", package.name)
        write("namcap.txt", report)
        if " E: " in report:
            raise RuntimeError(f"Inspect namcap errors in {OUT}")
        return package.name


def stage(*, arch=False):
    if not (ROOT / "packaging/arch/PKGBUILD-unified").is_file():
        raise ValueError("Release staging requires the source checkout")
    if RELEASE.is_symlink():
        raise ValueError("Refusing a linked release directory")
    OUT.mkdir(parents=True, exist_ok=False)
    files = [ROOT / name for name in (
        "scripts/kgirl_unified.py", "packaging/arch/PKGBUILD-unified",
        "README.md", "NOTICE", "LICENSE", "THIRD_PARTY.md", "docs/UNIFIED.md",
        "docs/CONTROL.md", "docs/MORPH.md", "docs/INSTALL.md", "docs/hookdept/README.md", "packaging/arch/kgirl-unified",
        "packaging/arch/kgirl-unified.desktop", "packaging/arch/kgirl-studio.png",
    )]
    files.extend((ROOT / "LICENSES").glob("*.txt"))
    installers = sorted((ROOT / "packaging/install").glob("*.sh"))
    files.extend(installers)
    hooks = sorted((ROOT / "scripts/hooks").glob("*.py"))
    if len(hooks) != 8:
        raise ValueError("Review the hook list before packaging")
    files.extend(hooks)
    files.append(ROOT / "tests/harness/test_restricted_actions.py")
    files.extend((ROOT / "tests/morph").glob("*_requests.json"))
    for suite in ("unified", "hookdept", "control", "morph"):
        files.extend((ROOT / "tests" / suite).glob("*.py"))
    for file in (ROOT / "src/kgirl").rglob("*"):
        if (file.is_file() and file != ROOT / "src/kgirl/setup.py"
                and file.suffix in {".py", ".css", ".html", ".js", ".c"}):
            files.append(file)
    with tarfile.open(OUT / SOURCE, "x:gz") as archive:
        for file in sorted(files):
            rel = file.relative_to(ROOT)
            if (file.resolve() != file or not file.is_file()
                    or any(p.startswith(".") or p == "private" for p in rel.parts)):
                raise ValueError(f"Unexpected release input {rel}")
            info = archive.gettarinfo(str(file), arcname=f"{NAME}/{rel}")
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with file.open("rb") as source:
                archive.addfile(info, source)
    recipe = (ROOT / "packaging/arch/PKGBUILD-unified").read_text()
    pinned = recipe.replace("@SOURCE_SHA256@", digest(OUT / SOURCE))
    if pinned == recipe or "SKIP" in pinned:
        raise ValueError("Missing source checksum placeholder")
    write("PKGBUILD", pinned)
    for script in installers:
        write(script.name, script.read_text())
        (OUT / script.name).chmod(0o755)
    write("INSTALL.md", (ROOT / "docs/INSTALL.md").read_text())
    write("MORPH.md", (ROOT / "docs/MORPH.md").read_text())
    write("CONTROL.md", (ROOT / "docs/CONTROL.md").read_text())
    write("UNIFIED.md", (ROOT / "docs/UNIFIED.md").read_text())
    for name in ("README.md", "LICENSE", "NOTICE", "THIRD_PARTY.md"):
        write(name, (ROOT / name).read_text())
    for license_file in (ROOT / "LICENSES").glob("*.txt"):
        write(f"LICENSES/{license_file.name}", license_file.read_text())
    package = build_arch() if arch else "Source only"
    if arch:                                     # the two files an AUR repository holds
        for name in ("PKGBUILD", ".SRCINFO"):
            write(f"packages/aur/{name}", (OUT / name).read_text())
    status = {"package": package, "status": "Local release candidate. Publication withheld.",
              "notes": "Local files only. No upload or installation."}
    write("packages/aur/STATUS.json", json.dumps(status, indent=2) + "\n")
    manifest = {"created": datetime.now(timezone.utc).isoformat(), "items": [
        {"relative_path": str(p.relative_to(OUT)), "file_size": p.stat().st_size, "sha256": digest(p),
         "classification": "LOCAL", "preservation_status": "staged"}
        for p in sorted(OUT.rglob("*")) if p.is_file()]}
    write("MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    write("presentation/index.html", render_portal_html(manifest=manifest, aur_info=status))
    write("SHA256SUMS", "".join(f"{digest(p)}  {p.relative_to(OUT)}\n"
                                for p in sorted(OUT.rglob("*")) if p.is_file()))
    if verify_collection(OUT) != "VERIFIED":
        raise ValueError("Staging checksum failure")
    print(OUT, len(files), "source files, checksums verified")


if __name__ == "__main__":
    stage()
