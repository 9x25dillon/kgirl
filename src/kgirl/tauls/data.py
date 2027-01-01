"""Corpus → token shards for TA-ULS, and the deterministic batch sampler that reads them.

    roots ─walk (sorted)─▶ text files ─filter─▶ exact dedupe (sha1) ─▶ documents
          ─split by sha─▶ train / val ─tokenize─▶ train.bin, val.bin (uint16/uint32 memmap)
                                               └─▶ meta.json, manifest.jsonl

Nothing in the repositories is changed or deleted: deduplication only decides which copy of a
vendored file is *read*. Each document is framed as

    # file: <repo>/<relative path>\\n<text><|endoftext|>

so the model learns what kind of file it is writing. Verified Soup trajectories
(`python -m kgirl.harness soup export-sft out.jsonl`, active-only) can be added as chat-formatted
documents with --sft.

The sampler is stateless: the windows of step n are a pure function of (seed, split, n), so a
resumed run sees exactly the batches an uninterrupted run would have seen.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from . import chaos
from .tokenizer import EOT, Tokenizer

TEXT_EXTS = frozenset((
    ".py", ".pyi", ".md", ".rst", ".txt", ".jl", ".rs", ".go", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
    ".c", ".h", ".cc", ".cpp", ".hpp", ".java", ".kt", ".swift", ".zig", ".sh", ".toml", ".yaml", ".yml",
    ".ini", ".cfg", ".sql", ".html", ".css", ".tex", ".json"))
SKIP_DIRS = frozenset((".git", "node_modules", "__pycache__", ".venv", "venv", "env", ".mypy_cache",
                       ".pytest_cache", ".tox", "dist", "build", "site-packages", ".ipynb_checkpoints",
                       "outputs", "runs", ".kgirl"))
# These filters are intentionally conservative: a broad machine root must never turn private
# runtime state, browser artifacts, or credential-shaped files into training data.
SENSITIVE_DIRS = frozenset((
    "private", "secrets", "credentials", "browser", "browsers", "chrome", "chromium", "firefox",
    "profiles", "cookies", "cache", "caches", "agent_service", "wallets", "keystores",
))
SENSITIVE_NAMES = frozenset((
    "history", "history.json", "history.jsonl", "cookies", "cookies.sqlite", "login data",
    "logins.json", "key4.db", "wallet.dat", "credentials.json", "secrets.json",
    "main wallet.json", "hand_off.md", "handoff.md", "agents.md",
))
SENSITIVE_GLOBS = ("*.env", ".env.*", "*.pem", "*.key", "*.crt", "*.cer", "*.p12", "*.pfx",
                  "*.kdb", "*.kdbx", "*.sqlite", "*.sqlite3", "*.db", "*history*", "*cookies*",
                  "*password*.json", "*password*.txt", "*password*.yaml", "*credential*.json", "*credential*.txt",
                  "secret*.json", "secret*.txt", "secret*.yaml", "*wallet*", "*keystore*",
                  "token", "tokens", "token.txt", "token.json", "*token*.json", "*token*.txt", "*token*.env",
                  "*api_key*", "*apikey*", "*access_key*", "*private_key*", "id_rsa*", "authorized_keys",
                  "*.asc", "*.gpg", "oauth*.json", "oauth*.db")
LANGUAGE_BY_EXT = {
    ".rs": "rust", ".html": "html", ".htm": "html", ".js": "javascript", ".mjs": "javascript",
    ".cjs": "javascript", ".jsx": "javascript", ".ts": "typescript", ".tsx": "typescript",
    ".py": "python", ".pyi": "python", ".md": "markdown", ".json": "json", ".css": "css",
}
MAX_BYTES = 1 << 20
MAX_JSON_BYTES = 64 << 10


def language_for_path(path: str | Path) -> str:
    return LANGUAGE_BY_EXT.get(Path(path).suffix.lower(), "text")


def _sensitive_path(path: Path, root: Path) -> bool:
    rel_parts = {part.lower() for part in path.relative_to(root).parts[:-1]}
    name = path.name.lower()
    return bool(rel_parts.intersection(SENSITIVE_DIRS)
                or name in SENSITIVE_NAMES
                or any(fnmatch.fnmatch(name, pattern) for pattern in SENSITIVE_GLOBS))


@dataclass(frozen=True)
class Document:
    repo: str
    path: str
    sha: str
    text: str
    language: str = "text"

    def framed(self) -> str:
        return f"# file: {self.repo}/{self.path}\n{self.text}{EOT}"


def _is_text(raw: bytes) -> str | None:
    if b"\x00" in raw[:8192]:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    lines = text.count("\n") + 1
    if len(text) / lines > 400:                     # minified or one-line data dumps
        return None
    return text


def iter_documents(roots: Iterable[str | Path], exts: frozenset[str] = TEXT_EXTS,
                   max_bytes: int = MAX_BYTES, skip_dirs: frozenset[str] = SKIP_DIRS) -> Iterator[Document]:
    """Every distinct text document under the roots, in a deterministic order."""
    seen: set[str] = set()
    for root in sorted({Path(r).resolve() for r in roots}):
        repo = root.name
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in skip_dirs and not d.startswith(".") or d == ".claude")
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                ext = p.suffix.lower()
                if ext not in exts or p.is_symlink() or _sensitive_path(p, root):
                    continue
                try:
                    size = p.stat().st_size
                    if size == 0 or size > (MAX_JSON_BYTES if ext == ".json" else max_bytes):
                        continue
                    text = _is_text(p.read_bytes())
                except OSError:
                    continue
                if text is None or not text.strip():
                    continue
                sha = hashlib.sha1(text.encode("utf-8")).hexdigest()
                if sha in seen:
                    continue
                seen.add(sha)
                yield Document(repo, p.relative_to(root).as_posix(), sha, text, language_for_path(p))


def _format_sft_record(r: dict) -> str:
    """Render any kgirl SFT JSONL row (diff, chat, or jev/smith role) into chat-tagged text."""
    if isinstance(r.get("messages"), list):
        parts: list[str] = []
        if r.get("system"):
            parts.append(f"<|system|>{r['system']}")
        for m in r["messages"]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "user")).strip().lower()
            content = str(m.get("content", ""))
            tag = "<|assistant|>" if role == "assistant" else "<|system|>" if role == "system" else "<|user|>"
            parts.append(f"{tag}{content}")
        return "\n".join(parts)
    if "prompt" in r and "completion" in r:
        parts = []
        if r.get("system"):
            parts.append(f"<|system|>{r['system']}")
        parts.append(f"<|user|>{r['prompt']}")
        parts.append(f"<|assistant|>{r['completion']}")
        return "\n".join(parts)
    ctx = f"\nFiles: {r['context']}" if r.get("context") else ""
    return f"<|user|>{r.get('instruction', '')}{ctx}\n<|assistant|>{r.get('output', '')}"


def iter_sft(path: str | Path) -> Iterator[Document]:
    """Chat-formatted documents from diff (`soup export-sft`), chat (`evolve`), or role (`jev`/`smith`) JSONL."""
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        text = _format_sft_record(r)
        if not text.strip():
            continue
        yield Document("soup", f"sft/{i}", hashlib.sha1(text.encode("utf-8")).hexdigest(), text)


def is_val(sha: str, val_permille: int) -> bool:
    return int(sha[:8], 16) % 1000 < val_permille


def build(roots: Iterable[str | Path], tokenizer: Tokenizer, out_dir: str | Path, val_permille: int = 50,
          sft: str | Path | None = None, log=print) -> dict:
    """Write train.bin / val.bin / meta.json / manifest.jsonl under out_dir; return the meta."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if tokenizer.vocab_size <= 65536 else np.uint32
    docs = list(iter_documents(roots))
    if sft:
        docs += list(iter_sft(sft))
    if not docs:
        raise ValueError("no documents found under the given roots")
    splits = ["val" if is_val(d.sha, val_permille) else "train" for d in docs]
    if len(docs) > 1 and "val" not in splits:      # tiny corpora: guarantee a validation document
        splits[min(range(len(docs)), key=lambda i: docs[i].sha)] = "val"
    if "train" not in splits:
        splits[0] = "train"
    files = {s: open(out / f"{s}.bin.tmp", "wb") for s in ("train", "val")}
    tokens = {"train": 0, "val": 0}
    nbytes = {"train": 0, "val": 0}
    ndocs = {"train": 0, "val": 0}
    languages: dict[str, dict[str, int]] = {}
    with open(out / "manifest.jsonl.tmp", "w", encoding="utf-8") as man:
        for d, s in zip(docs, splits):
            text = d.framed()
            ids = np.asarray(tokenizer.encode(text), dtype=dtype)
            files[s].write(ids.tobytes())
            token_count = int(len(ids))
            byte_count = len(text.encode("utf-8"))
            tokens[s] += token_count
            nbytes[s] += byte_count
            ndocs[s] += 1
            lang_stats = languages.setdefault(d.language, {"docs": 0, "bytes": 0, "tokens": 0})
            lang_stats["docs"] += 1
            lang_stats["bytes"] += byte_count
            lang_stats["tokens"] += token_count
            man.write(json.dumps({"repo": d.repo, "path": d.path, "sha": d.sha, "language": d.language,
                                  "split": s, "tokens": token_count}) + "\n")
    for s, f in files.items():
        f.close()
        os.replace(out / f"{s}.bin.tmp", out / f"{s}.bin")
    os.replace(out / "manifest.jsonl.tmp", out / "manifest.jsonl")
    meta = {"version": 1, "tokenizer_sha": tokenizer.sha, "vocab_size": tokenizer.vocab_size,
            "dtype": np.dtype(dtype).name, "tokens": tokens, "bytes": nbytes, "docs": ndocs,
            "languages": dict(sorted(languages.items())),
            "roots": [str(Path(r).resolve()) for r in roots], "sft": str(sft) if sft else None,
            "val_permille": val_permille}
    tmp = out / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp, out / "meta.json")
    log(f"docs train={ndocs['train']} val={ndocs['val']}  tokens train={tokens['train']:,} val={tokens['val']:,}  "
        f"bytes/token={sum(nbytes.values()) / max(1, sum(tokens.values())):.2f}")
    return meta


class TokenData:
    """Memory-mapped token shards plus the stateless chaos window sampler."""

    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        dt = np.dtype(self.meta["dtype"])
        self.split = {s: np.memmap(self.dir / f"{s}.bin", dtype=dt, mode="r") for s in ("train", "val")
                      if (self.dir / f"{s}.bin").stat().st_size > 0}

    def tokens(self, split: str) -> int:
        return len(self.split[split]) if split in self.split else 0

    def bytes_per_token(self, split: str) -> float:
        return self.meta["bytes"][split] / max(1, self.meta["tokens"][split])

    def windows(self, split: str, step: int, batch: int, ctx: int, seed: float) -> tuple[np.ndarray, np.ndarray]:
        """(x, y) int64 arrays of shape (batch, ctx): chaos-chosen windows for this step."""
        data = self.split[split]
        hi = len(data) - ctx - 1
        if hi <= 0:
            raise ValueError(f"{split} has {len(data)} tokens, fewer than ctx+1 = {ctx + 1}")
        u = chaos.uniform(batch, seed, chaos.stream_id("batch", split), start=step * batch)
        offs = np.minimum((u * hi).astype(np.int64), hi - 1)
        x = np.stack([data[o:o + ctx] for o in offs]).astype(np.int64)
        y = np.stack([data[o + 1:o + 1 + ctx] for o in offs]).astype(np.int64)
        return x, y

    def sequential(self, split: str, batch: int, ctx: int, max_tokens: int | None = None) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Non-overlapping windows covering the split in order (for evaluation)."""
        data = self.split[split]
        n = (len(data) - 1) // ctx
        if max_tokens:
            n = min(n, max(1, max_tokens // ctx))
        for i in range(0, n, batch):
            rows = range(i, min(n, i + batch))
            x = np.stack([data[r * ctx:(r + 1) * ctx] for r in rows]).astype(np.int64)
            y = np.stack([data[r * ctx + 1:(r + 1) * ctx + 1] for r in rows]).astype(np.int64)
            yield x, y
