"""Non-overridable path and argv restrictions shared by local kgirl tools."""

import re
from pathlib import Path

_PRIVATE = re.compile(
    r"wallet|^UTC--|(?:^|[^a-z0-9])(?:keys?|tokens?|secrets?|credentials?|passwords?|"
    r"passphrases?|oauth|auth|api[_-]?keys?|access[_-]?tokens?|keyring|keystore)"
    r"(?:$|[^a-z0-9])|^(?:id_rsa|id_dsa|id_ed25519|id_ecdsa|privatekey|"
    r"authorized_keys|\.netrc|\.npmrc|\.pypirc|\.ssh|\.gnupg|\.aws)(?:$|\.)|"
    r"\.(?:pem|ppk|pfx|p12|jks|kdbx|key|gpg|asc)$",
    re.IGNORECASE,
)


def restricted_name(raw: str) -> bool:
    """Check every path component, including a parent given through an option."""
    for part in str(raw).replace("\\", "/").split("/"):
        part = part.strip(" \t'\"")
        if part.lower().startswith(".env"):
            return True
        if _PRIVATE.search(part):
            return True
    return False


def restricted_path(path: Path) -> bool:
    try:
        return restricted_name(str(path)) or restricted_name(str(path.resolve()))
    except (OSError, RuntimeError, ValueError):
        return True


def command_denial(argv: list[str], root: Path | None = None) -> str | None:
    """Check direct programs, wrapped programs, assignment values and option paths."""
    for index, word in enumerate(argv):
        word = str(word).strip()
        if (
            index
            and word.startswith("-")
            and "c" in word
            and Path(argv[index - 1]).name
            in {"bash", "sh", "zsh", "fish", "dash", "ksh", "ash"}
        ):
            return "shell command strings cannot be checked safely"
        program = word.rsplit("/", 1)[-1].lower()
        if program in {"sudo", "su", "doas", "pkexec"}:
            return "privileged commands are blocked"
        if program == "rm":
            for flag in argv[index + 1 :]:
                if flag == "--":
                    break
                if flag.startswith("--"):
                    if len(flag) > 2 and any(
                        opt.startswith(flag) for opt in ("--recursive", "--force")
                    ):
                        return "recursive or forced removal is blocked"
                elif flag.startswith("-") and any(ch in flag for ch in "rRf"):
                    return "recursive or forced removal is blocked"
        key, sep, value = word.partition("=")
        if restricted_name(key) or (sep and restricted_name(value)):
            return "protected file or credential argument"
        candidate = (value if sep else word).lstrip("<>")
        if candidate and restricted_name(candidate):
            return "protected file or credential argument"
        if root is not None and candidate and not candidate.startswith("-"):
            target = root / candidate
            try:
                if target.is_symlink() or "/" in candidate:
                    resolved = target.resolve()
                    if restricted_name(str(resolved)):
                        return "protected file or credential argument"
                    if resolved.name in {"sudo", "su", "doas", "pkexec", "rm"}:
                        return "privileged or destructive executable"
            except (OSError, RuntimeError, ValueError):
                return "cannot validate command path"
    return None
