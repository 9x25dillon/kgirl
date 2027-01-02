from __future__ import annotations
import hashlib, hmac, os, re, secrets
from pathlib import Path

_SESSION = re.compile(r"^s_[0-9a-f]{32}$")

def validate_session_id(value: str) -> bool:
    return bool(_SESSION.fullmatch(value))

def mint_session_id() -> str:
    return "s_" + secrets.token_hex(16)

def workspace_fingerprint(workspace: str | os.PathLike[str]) -> str:
    root = Path(workspace).expanduser().resolve()
    git = root / ".git"
    try:
        common = (git / "commondir").read_text(encoding="utf-8").strip()
        anchor = (git / common).resolve() if common else git.resolve()
    except OSError:
        anchor = git.resolve()
    payload = f"{root}\0{anchor}".encode()
    return hashlib.sha256(payload).hexdigest()

def install_secret(home: str | os.PathLike[str]) -> bytes:
    path = Path(home).expanduser() / "secrets" / "guild-install.key"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        value = path.read_bytes()
    except OSError:
        value = secrets.token_bytes(32)
        flags = 0o600
        old = os.umask(0o077)
        try:
            path.write_bytes(value)
            path.chmod(flags)
        finally:
            os.umask(old)
    if len(value) < 32:
        raise ValueError("guild install key is too short")
    return value

def workspace_token(home: str | os.PathLike[str], workspace: str | os.PathLike[str]) -> str:
    return hmac.new(install_secret(home), workspace_fingerprint(workspace).encode(), hashlib.sha256).hexdigest()
