"""Check the files listed in a local release without following symbolic links."""

import hashlib
import re
from pathlib import Path

from ..access_rules import restricted_name


def verify_collection(root: Path) -> str:
    """VERIFIED refers to the listed bytes only, not authenticity or completeness."""
    sums = root / "SHA256SUMS"
    if not root.is_dir():
        return "MISSING"
    if sums.is_symlink():
        return "FAILED"
    if not sums.exists():
        return "UNCHECKED"
    if not sums.is_file():
        return "FAILED"
    seen = set()
    try:
        with sums.open(encoding="utf-8") as stream:
            for line in stream:
                match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line.rstrip("\n"))
                if not match:
                    return "FAILED"
                expected, name = match.groups()
                name = name.removeprefix("./")
                parts = name.split("/")
                if (name in seen or name == "SHA256SUMS" or "\\" in name
                        or any(p in ("", ".", "..") for p in parts)):
                    return "FAILED"
                seen.add(name)
                target = root
                for part in parts:
                    target = target / part
                    if target.is_symlink():
                        return "FAILED"
                if restricted_name(name) or not target.is_file():
                    return "FAILED"
                digest = hashlib.sha256()
                with target.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                if digest.hexdigest() != expected.lower():
                    return "FAILED"
    except (OSError, ValueError):
        return "FAILED"
    return "VERIFIED" if "MANIFEST.json" in seen else "FAILED"
