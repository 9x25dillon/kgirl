"""Pure-stdlib GGUF v3 inspector, LFS verifier, tensor slice reader, and tokenizer extractor.

All operations against model source directories are strictly read-only.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import Flash1214Error

GGUF_MAGIC = b"GGUF"

GGUF_TYPE: dict[int, str] = {
    0: "u8",
    1: "i8",
    2: "u16",
    3: "i16",
    4: "u32",
    5: "i32",
    6: "f32",
    7: "bool",
    8: "str",
    9: "arr",
    10: "u64",
    11: "i64",
    12: "f64",
}

GGUF_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}

GGML_TYPE: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
    34: "TQ1_0",
    35: "TQ2_0",
    39: "MXFP4",
}

# Element counts per block and bytes per block for byte-size verification.
GGML_BLOCK_INFO: dict[str, tuple[int, int]] = {
    "F32": (1, 4),
    "F16": (1, 2),
    "BF16": (1, 2),
    "F64": (1, 8),
    "I8": (1, 1),
    "I16": (1, 2),
    "I32": (1, 4),
    "I64": (1, 8),
    "Q8_0": (32, 34),
    "MXFP4": (32, 17),
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    dtype: str
    dtype_id: int
    offset: int

    @property
    def numel(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    def byte_size(self) -> int | None:
        info = GGML_BLOCK_INFO.get(self.dtype)
        if info is None:
            return None
        block_elems, block_bytes = info
        if self.numel % block_elems != 0:
            return None
        return (self.numel // block_elems) * block_bytes

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dims": list(self.dims),
            "dtype": self.dtype,
            "offset": self.offset,
            "numel": self.numel,
            "byte_size": self.byte_size(),
        }


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _read_str(f) -> str:
    raw_len = f.read(8)
    if len(raw_len) != 8:
        raise Flash1214Error("truncated GGUF string length")
    n = struct.unpack("<Q", raw_len)[0]
    data = f.read(n)
    if len(data) != n:
        raise Flash1214Error(f"truncated GGUF string body (wanted {n}, got {len(data)})")
    return data.decode("utf-8", errors="replace")


def _skip_val(f, t: int) -> None:
    if t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, os.SEEK_CUR)
    elif t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in GGUF_FMT:
            f.seek(cnt * GGUF_FMT[et][1], os.SEEK_CUR)
        else:
            for _ in range(cnt):
                _skip_val(f, et)
    elif t in GGUF_FMT:
        f.seek(GGUF_FMT[t][1], os.SEEK_CUR)
    else:
        raise Flash1214Error(f"unknown GGUF value type: {t}")


def _read_val(f, t: int, *, max_array: int | None = 64) -> Any:
    if t == 8:
        return _read_str(f)
    if t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if max_array is None or cnt <= max_array:
            return [_read_val(f, et, max_array=max_array) for _ in range(cnt)]
        sample = [_read_val(f, et, max_array=max_array) for _ in range(min(5, cnt))]
        for _ in range(cnt - len(sample)):
            _skip_val(f, et)
        return {"_type": GGUF_TYPE.get(et, str(et)), "_len": cnt, "sample": sample}
    if t in GGUF_FMT:
        fmt, sz = GGUF_FMT[t]
        raw = f.read(sz)
        if len(raw) != sz:
            raise Flash1214Error(f"truncated GGUF scalar (type {t})")
        return struct.unpack(fmt, raw)[0]
    raise Flash1214Error(f"unknown GGUF value type: {t}")


def parse_gguf(
    path: str | Path,
    *,
    full_keys: set[str] | None = None,
    max_array: int = 64,
) -> dict[str, Any]:
    """Parse a GGUF v2/v3 file header, KV metadata, and tensor table strictly read-only."""
    p = Path(path)
    file_size = p.stat().st_size
    if file_size < 24:
        with open(p, "rb") as f:
            head = f.read(64)
        raise Flash1214Error(f"not a valid GGUF (size={file_size}, head={head!r})")

    with open(p, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != GGUF_MAGIC:
            f.seek(0)
            head = f.read(64)
            raise Flash1214Error(f"invalid GGUF magic {magic!r} (head={head!r})")
        if version not in (2, 3):
            raise Flash1214Error(f"unsupported GGUF version {version}")

        kvs: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_str(f)
            val_type = struct.unpack("<I", f.read(4))[0]
            if full_keys is not None and key in full_keys:
                kvs[key] = _read_val(f, val_type, max_array=None)
            else:
                kvs[key] = _read_val(f, val_type, max_array=max_array)

        tensors: list[TensorInfo] = []
        type_counts: collections.Counter[str] = collections.Counter()
        for _ in range(n_tensors):
            name = _read_str(f)
            n_dim = struct.unpack("<I", f.read(4))[0]
            dims = tuple(struct.unpack(f"<{n_dim}Q", f.read(8 * n_dim)))
            dtype_id = struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            dtype = GGML_TYPE.get(dtype_id, f"UNKNOWN_{dtype_id}")
            type_counts[dtype] += 1
            tensors.append(TensorInfo(name=name, dims=dims, dtype=dtype, dtype_id=dtype_id, offset=offset))

        header_end = f.tell()

    alignment = int(kvs.get("general.alignment", 32) or 32)
    data_start = ((header_end + alignment - 1) // alignment) * alignment

    # Verify tensor byte bounds when block sizes are known.
    truncated = False
    max_end = data_start
    for t in tensors:
        b = t.byte_size()
        if b is not None:
            end = data_start + t.offset + b
            if end > max_end:
                max_end = end
            if end > file_size:
                truncated = True

    return {
        "path": str(p),
        "filename": p.name,
        "file_size": file_size,
        "magic": magic.decode("ascii"),
        "version": version,
        "alignment": alignment,
        "header_end": header_end,
        "data_start": data_start,
        "expected_min_size": max_end,
        "truncated": truncated,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "type_counts": dict(type_counts),
        "kv": kvs,
        "tensors": [t.as_dict() for t in tensors],
    }


def bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    """Convert raw little-endian BF16 bytes to float32 numpy array without torch."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).copy()


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Convert float32 numpy array to BF16 bytes using round-to-nearest-even."""
    f32 = np.asarray(arr, dtype=np.float32).ravel()
    u32 = f32.view(np.uint32)
    rounding_bias = ((u32 >> 16) & 1) + np.uint32(0x7FFF)
    bf16 = ((u32 + rounding_bias) >> 16).astype("<u2")
    return bf16.tobytes()


def read_gguf_tensor_slice(
    path: str | Path,
    tensor_name: str,
    *,
    start_elem: int = 0,
    count: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a contiguous element slice of an F32 or BF16 tensor strictly read-only."""
    meta = parse_gguf(path, max_array=1)
    data_start = meta["data_start"]
    match = next((t for t in meta["tensors"] if t["name"] == tensor_name), None)
    if match is None:
        raise Flash1214Error(f"tensor {tensor_name!r} not found in {path}")
    dtype = match["dtype"]
    if dtype not in ("F32", "BF16"):
        raise Flash1214Error(f"tensor {tensor_name!r} has unsupported slice dtype {dtype}")
    elem_bytes = 4 if dtype == "F32" else 2
    numel = int(match["numel"])
    if start_elem < 0 or start_elem >= numel:
        raise Flash1214Error(f"start_elem {start_elem} out of range for numel={numel}")
    read_count = (numel - start_elem) if count is None else int(count)
    if read_count <= 0 or start_elem + read_count > numel:
        raise Flash1214Error(f"invalid slice [{start_elem}:{start_elem + read_count}] for numel={numel}")

    abs_off = data_start + int(match["offset"]) + start_elem * elem_bytes
    with open(path, "rb") as f:
        f.seek(abs_off)
        raw = f.read(read_count * elem_bytes)
    if len(raw) != read_count * elem_bytes:
        raise Flash1214Error(f"short read on tensor {tensor_name!r}")

    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").copy()
    else:
        arr = bf16_bytes_to_f32(raw)

    slice_sha = hashlib.sha256(raw).hexdigest()
    return arr, {
        "path": str(path),
        "tensor": tensor_name,
        "dtype": dtype,
        "dims": match["dims"],
        "start_elem": start_elem,
        "count": read_count,
        "raw_byte_len": len(raw),
        "raw_sha256": slice_sha,
    }


def parse_lfs_pointer(text: str) -> dict[str, Any] | None:
    """Parse a git-lfs pointer document into {oid_sha256, size} or None."""
    if not text.startswith("version https://git-lfs.github.com/spec/v1"):
        return None
    oid_m = re.search(r"oid sha256:([0-9a-f]{64})", text)
    size_m = re.search(r"size (\d+)", text)
    if not oid_m or not size_m:
        return None
    return {"oid_sha256": oid_m.group(1), "size": int(size_m.group(1))}


def get_repo_lfs_pointers(repo_dir: str | Path, ref: str = "HEAD") -> dict[str, dict[str, Any]]:
    """Read git-lfs pointers tracked at `ref` without touching working tree files."""
    repo = Path(repo_dir)
    if not (repo / ".git").exists():
        return {}
    proc = subprocess.run(
        ["git", "-C", str(repo), "ls-tree", "-r", "--name-only", ref],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for name in proc.stdout.splitlines():
        if not name.endswith(".gguf"):
            continue
        blob = subprocess.run(
            ["git", "-C", str(repo), "show", f"{ref}:{name}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if blob.returncode == 0:
            ptr = parse_lfs_pointer(blob.stdout)
            if ptr is not None:
                out[name] = ptr
    return out


def classify_artifact_role(filename: str) -> str:
    low = filename.lower()
    if low.startswith("dspark-") and low.endswith(".gguf"):
        return "draft_sidecar"
    if low.startswith("mmproj-") and low.endswith(".gguf"):
        return "vision_projector"
    if low.startswith("engram-") and low.endswith(".gguf"):
        return "engram_table"
    if "cloudroom-" in low and low.endswith(".gguf"):
        return "core_quant"
    if "oblit_receipt" in low:
        return "surgery_receipt"
    if "directions" in low:
        return "directions_report"
    if low.startswith("evals/") or low.endswith(".jsonl"):
        return "eval_data"
    if low.endswith(".md"):
        return "documentation"
    if low.endswith(".png"):
        return "asset"
    return "other"


def extract_deepseek_tokenizer(
    dspark_gguf_path: str | Path,
    out_dir: str | Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Extract the real 129,280-token DeepSeek-V4.1 BPE tokenizer and chat template from dspark GGUF.

    Strictly read-only on `dspark_gguf_path`. Writes `tokenizer.json` (HuggingFace tokenizers format),
    `chat_template.jinja`, and `tokenizer_meta.json` under `out_dir`.
    """
    src = Path(dspark_gguf_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if expected_sha256 is not None:
        actual = sha256_file(src)
        if actual != expected_sha256:
            raise Flash1214Error(f"source GGUF SHA mismatch: expected {expected_sha256}, got {actual}")

    meta = parse_gguf(
        src,
        full_keys={
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.token_type",
            "tokenizer.ggml.merges",
            "tokenizer.chat_template",
        },
        max_array=64,
    )
    kv = meta["kv"]
    tokens: list[str] = kv["tokenizer.ggml.tokens"]
    token_types: list[int] = kv["tokenizer.ggml.token_type"]
    merges: list[str] = kv["tokenizer.ggml.merges"]
    chat_template: str = kv.get("tokenizer.chat_template", "")

    if len(tokens) != len(token_types):
        raise Flash1214Error("tokenizer tokens and token_type lengths differ")

    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    added_tokens: list[dict[str, Any]] = []
    for idx, (tok, ttype) in enumerate(zip(tokens, token_types)):
        if ttype in (3, 4):
            added_tokens.append(
                {
                    "id": idx,
                    "content": tok,
                    "single_word": False,
                    "lstrip": False,
                    "rstrip": False,
                    "normalized": False,
                    "special": ttype == 3,
                }
            )

    # Convert "a b" merge strings to tuple pairs for tokenizers >= 0.20 compatibility.
    merge_pairs = [m.split(" ", 1) for m in merges if " " in m]

    # DeepSeek-V4.1 (gpt2 / joyai-llm byte-level BPE) split regex matching GPT-2/DeepSeek classes.
    split_pattern = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    hf_tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": split_pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merge_pairs,
        },
    }

    tok_path = out / "tokenizer.json"
    tmpl_path = out / "chat_template.jinja"
    meta_path = out / "tokenizer_meta.json"

    tok_path.write_text(json.dumps(hf_tok, ensure_ascii=False), encoding="utf-8")
    tmpl_path.write_text(chat_template, encoding="utf-8")

    tok_sha = sha256_file(tok_path)
    tmpl_sha = sha256_file(tmpl_path)

    info = {
        "source_gguf": str(src.name),
        "model_family": kv.get("tokenizer.ggml.model"),
        "pre_tokenizer": kv.get("tokenizer.ggml.pre"),
        "vocab_size": len(tokens),
        "merge_count": len(merge_pairs),
        "added_token_count": len(added_tokens),
        "bos_token_id": kv.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": kv.get("tokenizer.ggml.eos_token_id"),
        "padding_token_id": kv.get("tokenizer.ggml.padding_token_id"),
        "mask_token_id": kv.get("tokenizer.ggml.mask_token_id"),
        "add_bos_token": kv.get("tokenizer.ggml.add_bos_token"),
        "add_eos_token": kv.get("tokenizer.ggml.add_eos_token"),
        "clean_spaces": kv.get("tokenizer.ggml.clean_spaces"),
        "bos_token": tokens[int(kv["tokenizer.ggml.bos_token_id"])] if "tokenizer.ggml.bos_token_id" in kv else None,
        "eos_token": tokens[int(kv["tokenizer.ggml.eos_token_id"])] if "tokenizer.ggml.eos_token_id" in kv else None,
        "tokenizer_json_sha256": tok_sha,
        "chat_template_sha256": tmpl_sha,
        "chat_template_bytes": len(chat_template.encode("utf-8")),
        "tokenizer_json_path": str(tok_path),
        "chat_template_path": str(tmpl_path),
        "note": "Extracted read-only from GGUF KV metadata; joyai-llm pre-tokenizer approximated with HF Sequence(Split, ByteLevel).",
    }
    meta_path.write_text(json.dumps(info, indent=2, sort_keys=True), encoding="utf-8")
    return info


def inventory_source_repo(
    repo_dir: str | Path,
    *,
    stub_paths: list[str | Path] | None = None,
    hash_ggufs: bool = False,
) -> dict[str, Any]:
    """Produce a structured P0 inventory of the Cloudroom source repository."""
    repo = Path(repo_dir)
    lfs = get_repo_lfs_pointers(repo)

    git_head = None
    if (repo / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            git_head = proc.stdout.strip()

    artifacts: list[dict[str, Any]] = []
    for root, dirs, files in os.walk(repo):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        for fn in sorted(files):
            fp = Path(root) / fn
            rel = str(fp.relative_to(repo))
            sz = fp.stat().st_size
            role = classify_artifact_role(rel)
            entry: dict[str, Any] = {
                "relative_path": rel,
                "byte_size": sz,
                "role": role,
                "present": True,
                "status": "present",
            }
            if rel in lfs:
                entry["lfs_expected_sha256"] = lfs[rel]["oid_sha256"]
                entry["lfs_expected_size"] = lfs[rel]["size"]
            if rel.endswith(".gguf"):
                try:
                    hdr = parse_gguf(fp, max_array=4)
                    entry["gguf_version"] = hdr["version"]
                    entry["architecture"] = hdr["kv"].get("general.architecture")
                    entry["n_tensors"] = hdr["n_tensors"]
                    entry["n_kv"] = hdr["n_kv"]
                    entry["type_counts"] = hdr["type_counts"]
                    entry["truncated"] = hdr["truncated"]
                    entry["license"] = hdr["kv"].get("general.license")
                except Flash1214Error as exc:
                    entry["status"] = "invalid_gguf"
                    entry["error"] = str(exc)
                if hash_ggufs:
                    entry["sha256"] = sha256_file(fp)
                    if rel in lfs:
                        entry["lfs_match"] = (
                            entry["sha256"] == lfs[rel]["oid_sha256"] and sz == lfs[rel]["size"]
                        )
            elif sz <= 32 * 1024 * 1024:
                entry["sha256"] = sha256_file(fp)
            artifacts.append(entry)

    present_paths = {a["relative_path"] for a in artifacts}
    missing_lfs: list[dict[str, Any]] = []
    for name, ptr in sorted(lfs.items()):
        if name not in present_paths:
            missing_lfs.append(
                {
                    "relative_path": name,
                    "role": classify_artifact_role(name),
                    "present": False,
                    "status": "missing_lfs_blob",
                    "lfs_expected_sha256": ptr["oid_sha256"],
                    "lfs_expected_size": ptr["size"],
                }
            )

    stubs: list[dict[str, Any]] = []
    for sp in stub_paths or []:
        p = Path(sp)
        if not p.exists():
            continue
        sz = p.stat().st_size
        head = b""
        with open(p, "rb") as f:
            head = f.read(64)
        stubs.append(
            {
                "path": str(p),
                "filename": p.name,
                "byte_size": sz,
                "status": "auth_error_stub" if head.startswith(b"Auth failed") else "unknown_file",
                "preview": head.decode("utf-8", errors="replace"),
                "sha256": sha256_file(p) if sz <= 1024 * 1024 else None,
            }
        )

    return {
        "repo_dir": str(repo),
        "git_head": git_head,
        "artifacts": artifacts,
        "missing_lfs_blobs": missing_lfs,
        "external_stubs": stubs,
        "obliteration_present_as_artifact": False,
        "obliteration_status": (
            "baked_into_missing_core_ggufs_only; evals/oblit_receipt.json documents 26 FP8 attn.wo_b edits "
            "(L14-L39, 0/15360 MXFP4 experts touched); dspark and mmproj are untouched upstream sidecars; "
            "directions_v3_ffn_input.pt is not included in the repository"
        ),
    }
