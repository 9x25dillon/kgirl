"""Offline cross-tokenizer contract previews for the isolated Flash-1214 lane.

Supports:
- Real HuggingFace ``tokenizers.Tokenizer`` JSON (extracted DeepSeek-V4.1 & Qwen4 tokenizers).
- Real ``kgirl.tauls.tokenizer.Tokenizer`` byte-level BPE tokenizers.
- Structural role, tool-call, reasoning (``<think>``/``</think>``), stop-marker, and chat-template
  handling with exact single-template application and literal special-token isolation (user text
  can never spoof privileged control tokens).
- Byte-preserving reference path (decode ordinary spans -> optional normalization -> re-encode).
- Direct token-ID reuse verification against both vocabularies and boundary context.
- One-to-many and many-to-one span mapping discovery from dev traces, with support counts,
  collision detection, held-out token-ID validation, and immutable map versions.
- Destination context-budget enforcement before dispatch (typed ``ContextOverflowError``).
- Chunk-safe incremental streaming translation holding back incomplete UTF-8 sequences and
  partial control-token prefixes so streamed and non-streamed reconstructions match identically.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Protocol

from . import (
    ContextOverflowError,
    NormalizationError,
    TranslationError,
    UnsupportedControlTokenError,
)


class TokenizerAdapter(Protocol):
    name: str
    fingerprint: str
    vocab_size: int
    special_tokens: dict[str, int]
    eos_token: str | None
    bos_token: str | None

    def encode_ordinary(self, text: str) -> list[int]: ...
    def decode_ids(self, ids: list[int], skip_special: bool = False) -> str: ...
    def id_to_token(self, token_id: int) -> str | None: ...
    def token_to_id(self, token: str) -> int | None: ...


class HFTokenizerAdapter:
    """Adapter over a real HuggingFace ``tokenizers.Tokenizer`` loaded from ``tokenizer.json``."""

    def __init__(self, path: str | Path, *, name: str, eos_token: str | None = None, bos_token: str | None = None):
        from tokenizers import Tokenizer as HFTokenizer

        p = Path(path)
        raw = p.read_bytes()
        data = json.loads(raw.decode("utf-8"))
        self.name = name
        self.path = str(p)
        self.fingerprint = hashlib.sha256(raw).hexdigest()
        self._tok = HFTokenizer.from_file(str(p))
        self.vocab_size = self._tok.get_vocab_size(with_added_tokens=True)
        self.special_tokens: dict[str, int] = {}
        for item in data.get("added_tokens", []):
            if item.get("special"):
                self.special_tokens[item["content"]] = int(item["id"])
        self._id_to_special = {v: k for k, v in self.special_tokens.items()}
        # Build ordinary-safe fallback pattern to detect literal special strings in user text.
        self._bos_token = bos_token
        self._eos_token = eos_token
        self.bos_token = bos_token
        self.eos_token = eos_token

        # Temporarily note vocab for direct reuse verification.
        self._vocab: dict[str, int] = self._tok.get_vocab(with_added_tokens=True)
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._vocab.items()}

    def encode_ordinary(self, text: str) -> list[int]:
        if not text:
            return []
        # Prevent literal special tokens inside user text from mapping to privileged control IDs
        # by splitting around any known special string and encoding those characters as raw pieces.
        if not self.special_tokens:
            return list(self._tok.encode(text, add_special_tokens=False).ids)
        hits = [s for s in self.special_tokens if s in text]
        if not hits:
            return list(self._tok.encode(text, add_special_tokens=False).ids)
        # Split so each special substring is encoded character-by-character as ordinary text.
        pat = re.compile("(" + "|".join(re.escape(s) for s in sorted(hits, key=len, reverse=True)) + ")")
        ids: list[int] = []
        for part in pat.split(text):
            if not part:
                continue
            if part in self.special_tokens:
                # Encode each character individually so it cannot collapse into the special ID.
                for ch in part:
                    ids.extend(self._tok.encode(ch, add_special_tokens=False).ids)
            else:
                ids.extend(self._tok.encode(part, add_special_tokens=False).ids)
        return ids

    def decode_ids(self, ids: list[int], skip_special: bool = False) -> str:
        if not ids:
            return ""
        return self._tok.decode(ids, skip_special_tokens=skip_special)

    def id_to_token(self, token_id: int) -> str | None:
        return self._id_to_tok.get(token_id)

    def token_to_id(self, token: str) -> int | None:
        return self._vocab.get(token)


class TaulsTokenizerAdapter:
    """Adapter over kgirl's pure-Python byte-level BPE ``kgirl.tauls.tokenizer.Tokenizer``."""

    def __init__(self, tok, *, name: str = "kgirl-tauls-bpe"):
        self.name = name
        self._tok = tok
        payload = json.dumps(tok.to_dict(), sort_keys=True, separators=(",", ":"))
        self.fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        self.vocab_size = tok.vocab_size
        self.special_tokens = dict(tok.specials)
        self.eos_token = "<|endoftext|>" if "<|endoftext|>" in self.special_tokens else None
        self.bos_token = None

    def encode_ordinary(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self._tok.encode(text, allow_special=False))

    def decode_ids(self, ids: list[int], skip_special: bool = False) -> str:
        if not ids:
            return ""
        if skip_special:
            sp_ids = set(self.special_tokens.values())
            ids = [i for i in ids if i not in sp_ids]
        return self._tok.decode(ids)

    def id_to_token(self, token_id: int) -> str | None:
        if token_id in self._tok.special_text:
            return self._tok.special_text[token_id]
        if 0 <= token_id < len(self._tok.vocab):
            return self._tok.vocab[token_id].decode("latin-1")
        return None

    def token_to_id(self, token: str) -> int | None:
        return self.special_tokens.get(token)


@dataclass(frozen=True)
class CanonicalMessage:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    reasoning: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    tool_name: str | None = None


@dataclass(frozen=True)
class SpanRule:
    """A discovered cross-tokenizer span mapping rule."""

    src_ids: tuple[int, ...]
    dst_ids: tuple[int, ...]
    decoded_text: str
    kind: str  # "direct_reuse" | "one_to_many" | "many_to_one" | "many_to_many"
    support_count: int
    context_boundary: str  # "any" | "space_prefix" | "standalone"
    collisions: int = 0
    validated: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "src_ids": list(self.src_ids),
            "dst_ids": list(self.dst_ids),
            "decoded_text": self.decoded_text,
            "kind": self.kind,
            "support_count": self.support_count,
            "context_boundary": self.context_boundary,
            "collisions": self.collisions,
            "validated": self.validated,
        }


@dataclass(frozen=True)
class TokenMapVersion:
    """Immutable offline map. Qualification never authorizes downstream use."""
    version: str
    source_fingerprint: str
    dest_fingerprint: str
    rules: Mapping[tuple[int, ...], SpanRule] = field(default_factory=dict)
    max_src_len: int = 1
    parent_version: str | None = None
    active: bool = False
    stats: Mapping[str, Any] = field(default_factory=dict)
    contract_sha256: str = ""

    def __post_init__(self) -> None:
        if self.active:
            raise TranslationError("downstream map activation is blocked in this lane")
        # Statistics are scalar observations; reject mutable nested values.
        if any(not isinstance(v, (str, int, float, bool, type(None))) for v in self.stats.values()):
            raise TranslationError("map statistics must contain only scalar observations")
        object.__setattr__(self, "rules", MappingProxyType(dict(self.rules)))
        object.__setattr__(self, "stats", MappingProxyType(dict(self.stats)))

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "schema": "kgirl.flash1214.offline_token_map/v2",
            "version": self.version,
            "source_fingerprint": self.source_fingerprint,
            "dest_fingerprint": self.dest_fingerprint,
            "contract_sha256": self.contract_sha256,
            "rule_count": len(self.rules),
            "max_src_len": self.max_src_len,
            "parent_version": self.parent_version,
            "active": False,
            "stats": dict(self.stats),
            "rules": [self.rules[k].as_dict() for k in sorted(self.rules)],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        payload["map_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        return payload


@dataclass(frozen=True)
class TranslationTrace:
    direction: str  # "request_src_to_dst" | "response_dst_to_src"
    source_name: str
    dest_name: str
    source_fingerprint: str
    dest_fingerprint: str
    map_version: str
    normalization: str
    input_length: int
    output_length: int
    token_expansion_ratio: float
    alignment_spans: tuple[dict[str, Any], ...]
    special_tokens_handled: tuple[str, ...]
    literal_specials_isolated: int
    learned_rules_used: int
    direct_reuses_verified: int
    fallback_count: int
    fallback_reasons: tuple[str, ...]
    collisions_avoided: int
    template_applications: int
    context_limit: int
    roundtrip_exact: bool
    validation_ok: bool
    latency_ms: float
    output_ids: tuple[int, ...]
    output_text: str

    def as_summary(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "source_name": self.source_name,
            "dest_name": self.dest_name,
            "source_fingerprint": self.source_fingerprint[:16],
            "dest_fingerprint": self.dest_fingerprint[:16],
            "map_version": self.map_version,
            "normalization": self.normalization,
            "input_length": self.input_length,
            "output_length": self.output_length,
            "token_expansion_ratio": round(self.token_expansion_ratio, 4),
            "special_tokens_handled": list(self.special_tokens_handled),
            "literal_specials_isolated": self.literal_specials_isolated,
            "learned_rules_used": self.learned_rules_used,
            "direct_reuses_verified": self.direct_reuses_verified,
            "fallback_count": self.fallback_count,
            "fallback_reasons": list(self.fallback_reasons),
            "collisions_avoided": self.collisions_avoided,
            "template_applications": self.template_applications,
            "context_limit": self.context_limit,
            "roundtrip_exact": self.roundtrip_exact,
            "validation_ok": self.validation_ok,
            "latency_ms": round(self.latency_ms, 3),
        }


# Canonical control-token mapping across DeepSeek-V4.1, Qwen4, and kgirl TA-ULS.
CANONICAL_ROLE_TOKENS: dict[str, dict[str, tuple[str, str]]] = {
    "deepseek": {
        "bos": ("<｜begin▁of▁sentence｜>", ""),
        "system": ("", "\n\n"),
        "user": ("<｜User｜>", ""),
        "assistant": ("<｜Assistant｜>", "<｜end▁of▁sentence｜>"),
        "tool": ("<｜tool▁outputs▁begin｜>", "<｜tool▁outputs▁end｜>"),
        "think_open": ("<think>", ""),
        "think_close": ("</think>", ""),
    },
    "qwen4": {
        "bos": ("", ""),
        "system": ("<|im_start|>system\n", "<|im_end|>\n"),
        "user": ("<|im_start|>user\n", "<|im_end|>\n"),
        "assistant": ("<|im_start|>assistant\n", "<|im_end|>\n"),
        "tool": ("<|im_start|>user\n<tool_response>\n", "\n</tool_response><|im_end|>\n"),
        "think_open": ("<think>", ""),
        "think_close": ("</think>", ""),
    },
    "tauls": {
        "bos": ("", ""),
        "system": ("<|system|>", "\n"),
        "user": ("<|user|>", "\n"),
        "assistant": ("<|assistant|>", "<|endoftext|>"),
        "tool": ("<|user|>[tool] ", "\n"),
        "think_open": ("<think>", ""),
        "think_close": ("</think>", ""),
    },
}


def _normalize(text: str, mode: str) -> str:
    if mode == "none":
        return text
    if mode == "NFC":
        return unicodedata.normalize("NFC", text)
    if mode == "NFKC":
        return unicodedata.normalize("NFKC", text)
    raise NormalizationError(f"unsupported normalization mode: {mode!r}")


def _family_for(name: str) -> str:
    low = name.lower()
    if "deepseek" in low or "flash" in low or "dspark" in low:
        return "deepseek"
    if "qwen" in low:
        return "qwen4"
    return "tauls"


def _render_structural_template(
    messages: list[CanonicalMessage],
    dest_family: str,
    *,
    add_generation_prompt: bool = True,
    thinking: bool = False,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Render messages into ordered (kind, text) segments where kind is 'control' or 'ordinary'.

    Guarantees the destination chat template is applied exactly once and literal user text
    remains strictly separated from privileged control segments.
    """
    spec = CANONICAL_ROLE_TOKENS[dest_family]
    segments: list[tuple[str, str]] = []
    handled: list[str] = []

    bos = spec["bos"][0]
    if bos:
        segments.append(("control", bos))
        handled.append("bos")

    for msg in messages:
        if msg.role not in ("system", "user", "assistant", "tool"):
            raise UnsupportedControlTokenError(f"unsupported message role: {msg.role!r}")
        open_tok, close_tok = spec[msg.role]
        if open_tok:
            segments.append(("control", open_tok))
            handled.append(f"role_open:{msg.role}")
        if msg.reasoning:
            segments.append(("control", spec["think_open"][0]))
            segments.append(("ordinary", msg.reasoning))
            segments.append(("control", spec["think_close"][0]))
            handled.append("think_block")
        if msg.content:
            segments.append(("ordinary", msg.content))
        if msg.tool_calls:
            payload = json.dumps(list(msg.tool_calls), ensure_ascii=False, sort_keys=True)
            segments.append(("ordinary", payload))
            handled.append("tool_calls")
        if close_tok:
            segments.append(("control", close_tok))
            handled.append(f"role_close:{msg.role}")

    if add_generation_prompt:
        asst_open = spec["assistant"][0]
        if asst_open:
            segments.append(("control", asst_open))
            handled.append("generation_prompt")
        if thinking:
            segments.append(("control", spec["think_open"][0]))
            handled.append("think_start")

    return segments, handled


def _encode_control_segment(tok: TokenizerAdapter, text: str) -> list[int]:
    """Encode a trusted template control segment using real special IDs where present."""
    if not text:
        return []
    hits = [s for s in tok.special_tokens if s in text]
    if not hits:
        return tok.encode_ordinary(text)
    pat = re.compile("(" + "|".join(re.escape(s) for s in sorted(hits, key=len, reverse=True)) + ")")
    ids: list[int] = []
    for part in pat.split(text):
        if not part:
            continue
        if part in tok.special_tokens:
            ids.append(tok.special_tokens[part])
        else:
            ids.extend(tok.encode_ordinary(part))
    return ids


class BidirectionalTranslator:
    """Offline token transport and mapping previews; no downstream dispatch."""

    def __init__(
        self,
        source: TokenizerAdapter,
        dest: TokenizerAdapter,
        *,
        normalization: str = "none",
        context_limit: int = 4096,
        max_output_reserve: int = 256,
        source_template_sha256: str | None = None,
        dest_template_sha256: str | None = None,
    ):
        _normalize("", normalization)
        if context_limit <= 0 or not 0 <= max_output_reserve < context_limit:
            raise TranslationError("invalid context budget")
        for digest in (source_template_sha256, dest_template_sha256):
            if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise TranslationError("template identity must be a lowercase SHA-256 digest")
        self.source = source
        self.dest = dest
        self.normalization = normalization
        self.context_limit = context_limit
        self.max_output_reserve = max_output_reserve
        self.source_template_sha256 = source_template_sha256
        self.dest_template_sha256 = dest_template_sha256

        self._versions: dict[str, TokenMapVersion] = {}
        base = TokenMapVersion(
            version="ref-v1",
            source_fingerprint=source.fingerprint,
            dest_fingerprint=dest.fingerprint,
            contract_sha256=self.contract_record()["sha256"],
            stats={"kind": "byte_preserving_reference", "scope": "offline_only"},
        )
        self._versions["ref-v1"] = base

    def contract_record(self) -> dict[str, Any]:
        """Bind both vocabularies and reserved IDs; native template parity stays unverified."""
        def vocabulary(tok):
            return {
                "name": tok.name, "fingerprint": tok.fingerprint, "vocab_size": tok.vocab_size,
                "reserved": sorted(tok.special_tokens.items()),
                "bos": tok.bos_token, "eos": tok.eos_token,
            }
        record = {
            "schema": "kgirl.flash1214.reserved_translation_contract/v2",
            "source": vocabulary(self.source), "destination": vocabulary(self.dest),
            "normalization": self.normalization,
            "source_template_sha256": self.source_template_sha256,
            "dest_template_sha256": self.dest_template_sha256,
            "structural_renderer": CANONICAL_ROLE_TOKENS,
            "context_limit": self.context_limit, "max_output_reserve": self.max_output_reserve,
            "native_template_parity": "UNVERIFIED",
            "reverse_mapping": "reference_decode_reencode",
            "downstream_activation": "BLOCKED",
        }
        # Return detached JSON data so callers cannot change the renderer or vocabularies.
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
        result = json.loads(encoded)
        result["sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        return result

    @property
    def active_map(self) -> TokenMapVersion:
        """Compatibility accessor for the inactive reference contract."""
        return self._versions["ref-v1"]

    def list_versions(self) -> list[str]:
        return list(self._versions)

    def activate_map_version(self, version: str) -> TokenMapVersion:
        raise TranslationError(
            "downstream translation activation is blocked; use preview_map_version for offline tests"
        )

    def rollback_map_version(self) -> TokenMapVersion:
        """Offline previews never change the reference selection."""
        return self.active_map

    def _preview_map(self, version: str | None) -> TokenMapVersion:
        selected = self._versions.get(version or "ref-v1")
        if selected is None:
            raise TranslationError(f"unknown translation map version: {version!r}")
        if selected.contract_sha256 != self.contract_record()["sha256"]:
            raise TranslationError("translation contract changed; construct and validate a new version")
        if selected.version != "ref-v1" and selected.stats.get("qualified") is not True:
            raise TranslationError("unqualified map cannot be used for an offline preview")
        return selected

    @staticmethod
    def _ordinary_ids(tok: TokenizerAdapter, text: str) -> list[int]:
        ids = list(tok.encode_ordinary(text))
        if set(ids).intersection(tok.special_tokens.values()):
            raise UnsupportedControlTokenError("ordinary text encoded to a reserved control-token ID")
        return ids

    # ------------------------------------------------------------------ direct reuse & translation

    def verify_direct_reuse(self, src_id: int, dst_id: int, expected_text: str) -> bool:
        """Verify direct token-ID reuse against both tokenizer definitions and decoded output."""
        if (src_id != dst_id or src_id in self.source.special_tokens.values()
                or dst_id in self.dest.special_tokens.values()):
            return False
        s_tok = self.source.id_to_token(src_id)
        d_tok = self.dest.id_to_token(dst_id)
        if s_tok is None or d_tok is None or s_tok != d_tok:
            return False
        return (
            self.source.decode_ids([src_id]) == expected_text
            and self.dest.decode_ids([dst_id]) == expected_text
        )

    def _translate_ordinary_ids(
        self,
        src_ids: list[int],
        src_tok: TokenizerAdapter,
        dst_tok: TokenizerAdapter,
        *,
        use_active_rules: bool = True,
        preview_map: TokenMapVersion | None = None,
    ) -> tuple[list[int], dict[str, Any]]:
        """Pure candidate evaluation; never change the selected/reference version."""
        selected = preview_map or self.active_map
        rules = selected.rules if (use_active_rules and selected.source_fingerprint == src_tok.fingerprint and selected.dest_fingerprint == dst_tok.fingerprint) else {}
        max_len = selected.max_src_len if rules else 1

        out_ids: list[int] = []
        spans: list[dict[str, Any]] = []
        learned_used = 0
        direct_reuses = 0
        fallbacks = 0
        fallback_reasons: list[str] = []
        collisions_avoided = 0

        i = 0
        n = len(src_ids)
        while i < n:
            matched_rule: SpanRule | None = None
            if rules:
                for width in range(min(max_len, n - i), 0, -1):
                    cand = tuple(src_ids[i : i + width])
                    rule = rules.get(cand)
                    if rule is not None and rule.validated and rule.collisions == 0:
                        # Check context boundary condition before applying learned mapping.
                        prev_text = src_tok.decode_ids([src_ids[i - 1]]) if i > 0 else ""
                        if rule.context_boundary == "space_prefix" and not rule.decoded_text.startswith(" "):
                            collisions_avoided += 1
                            continue
                        if rule.context_boundary == "standalone" and (i > 0 and prev_text.strip() != ""):
                            collisions_avoided += 1
                            continue
                        matched_rule = rule
                        break

            if matched_rule is not None:
                # Double-check span decode matches expected text against current source IDs.
                actual_span_text = src_tok.decode_ids(list(matched_rule.src_ids))
                if actual_span_text == matched_rule.decoded_text:
                    out_ids.extend(matched_rule.dst_ids)
                    learned_used += 1
                    spans.append(
                        {
                            "src_range": [i, i + len(matched_rule.src_ids)],
                            "dst_len": len(matched_rule.dst_ids),
                            "mode": f"rule:{matched_rule.kind}",
                        }
                    )
                    i += len(matched_rule.src_ids)
                    continue
                collisions_avoided += 1
                fallbacks += 1
                fallback_reasons.append("span_context_mismatch")

            # Reference path: decode single token (or remaining fallback run) & re-encode.
            # Grouping contiguous unmatched IDs preserves multi-byte UTF-8 and BPE merges across boundaries!
            j = i + 1
            if rules:
                while j < n:
                    hit = False
                    for width in range(min(max_len, n - j), 0, -1):
                        if tuple(src_ids[j : j + width]) in rules:
                            hit = True
                            break
                    if hit:
                        break
                    j += 1
            else:
                j = n

            chunk_ids = src_ids[i:j]
            chunk_text = src_tok.decode_ids(chunk_ids, skip_special=False)
            norm_text = _normalize(chunk_text, self.normalization)
            dst_chunk = self._ordinary_ids(dst_tok, norm_text)

            # Check whether this exact single token could be directly reused identically.
            if len(chunk_ids) == 1 and len(dst_chunk) == 1 and self.verify_direct_reuse(chunk_ids[0], dst_chunk[0], norm_text):
                direct_reuses += 1
                mode = "direct_reuse_verified"
            else:
                fallbacks += 1
                if not fallback_reasons or fallback_reasons[-1] != "reference_decode_reencode":
                    fallback_reasons.append("reference_decode_reencode")
                mode = "reference"

            out_ids.extend(dst_chunk)
            spans.append({"src_range": [i, j], "dst_len": len(dst_chunk), "mode": mode})
            i = j

        return out_ids, {
            "spans": tuple(spans),
            "learned_rules_used": learned_used,
            "direct_reuses_verified": direct_reuses,
            "fallback_count": fallbacks,
            "fallback_reasons": tuple(fallback_reasons),
            "collisions_avoided": collisions_avoided,
        }

    # ------------------------------------------------------------------ offline request & response

    def translate_request(
        self,
        messages: list[CanonicalMessage],
        *,
        add_generation_prompt: bool = True,
        thinking: bool = False,
        apply_template: bool = True,
        enforce_budget: bool = True,
        use_active_rules: bool = True,
        preview_map_version: str | None = None,
    ) -> TranslationTrace:
        """Preview a request offline. No serving/dispatch or activation is performed."""
        selected = self._preview_map(preview_map_version)
        if preview_map_version is not None and not use_active_rules:
            raise TranslationError("preview_map_version requires explicit rule evaluation")
        t0 = time.perf_counter()
        dest_fam = _family_for(self.dest.name)
        if apply_template:
            segments, handled = _render_structural_template(
                messages, dest_fam, add_generation_prompt=add_generation_prompt, thinking=thinking
            )
            template_apps = 1
        else:
            segments = [("ordinary", m.content) for m in messages if m.content]
            handled = []
            template_apps = 0

        input_tokens = 0
        output_ids: list[int] = []
        all_spans: list[dict[str, Any]] = []
        learned_used = 0
        direct_reuses = 0
        fallbacks = 0
        fb_reasons: list[str] = []
        collisions = 0
        literal_specials = 0

        # Track plain user/assistant text for lossless round-trip verification.
        expected_ordinary: list[str] = []
        decoded_ordinary: list[str] = []

        for kind, text in segments:
            if not text:
                continue
            if kind == "control":
                c_ids = _encode_control_segment(self.dest, text)
                output_ids.extend(c_ids)
                input_tokens += len(c_ids)
                continue

            # Detect literal special-token strings inside untrusted ordinary text.
            for tok_set in (self.source.special_tokens, self.dest.special_tokens):
                for sp in tok_set:
                    if sp and sp in text:
                        literal_specials += 1

            norm_text = _normalize(text, self.normalization)
            expected_ordinary.append(norm_text)

            src_ids = self._ordinary_ids(self.source, norm_text)
            input_tokens += len(src_ids)

            dst_ids, meta = self._translate_ordinary_ids(
                src_ids, self.source, self.dest, use_active_rules=use_active_rules,
                preview_map=selected,
            )
            reference_ids = self._ordinary_ids(self.dest, norm_text)
            if dst_ids != reference_ids:
                raise TranslationError("preview differs from native destination token IDs")
            output_ids.extend(dst_ids)
            decoded_ordinary.append(self.dest.decode_ids(dst_ids, skip_special=False))
            all_spans.extend(meta["spans"])
            learned_used += meta["learned_rules_used"]
            direct_reuses += meta["direct_reuses_verified"]
            fallbacks += meta["fallback_count"]
            fb_reasons.extend(meta["fallback_reasons"])
            collisions += meta["collisions_avoided"]

        # Verify destination context budget BEFORE dispatch.
        usable_budget = self.context_limit - self.max_output_reserve
        if enforce_budget and len(output_ids) > usable_budget:
            raise ContextOverflowError(
                f"translated request ({len(output_ids)} tokens) exceeds destination usable budget "
                f"({usable_budget} = {self.context_limit} - {self.max_output_reserve})"
            )

        roundtrip_exact = "".join(expected_ordinary) == "".join(decoded_ordinary)
        out_text = self.dest.decode_ids(output_ids, skip_special=False)
        ratio = (len(output_ids) / input_tokens) if input_tokens else 1.0
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return TranslationTrace(
            direction="request_src_to_dst",
            source_name=self.source.name,
            dest_name=self.dest.name,
            source_fingerprint=self.source.fingerprint,
            dest_fingerprint=self.dest.fingerprint,
            map_version=selected.version,
            normalization=self.normalization,
            input_length=input_tokens,
            output_length=len(output_ids),
            token_expansion_ratio=ratio,
            alignment_spans=tuple(all_spans),
            special_tokens_handled=tuple(handled),
            literal_specials_isolated=literal_specials,
            learned_rules_used=learned_used,
            direct_reuses_verified=direct_reuses,
            fallback_count=fallbacks,
            fallback_reasons=tuple(dict.fromkeys(fb_reasons)),
            collisions_avoided=collisions,
            template_applications=template_apps,
            context_limit=self.context_limit,
            roundtrip_exact=roundtrip_exact,
            validation_ok=roundtrip_exact and template_apps <= 1,
            latency_ms=latency_ms,
            output_ids=tuple(output_ids),
            output_text=out_text,
        )

    def translate_response(
        self,
        dst_ids_or_text: list[int] | str,
        *,
        stop_markers: tuple[str, ...] = (),
        strip_eos: bool = True,
        use_active_rules: bool = True,
    ) -> TranslationTrace:
        """Preview reverse transport with the reference codec; no learned reverse-map claim."""
        selected = self._preview_map(None)
        t0 = time.perf_counter()
        handled: list[str] = []

        if isinstance(dst_ids_or_text, str):
            text_raw = dst_ids_or_text
            src_len = len(self.dest.encode_ordinary(text_raw))
        else:
            raw_ids = list(dst_ids_or_text)
            src_len = len(raw_ids)
            if strip_eos and self.dest.eos_token and self.dest.eos_token in self.dest.special_tokens:
                eos_id = self.dest.special_tokens[self.dest.eos_token]
                while raw_ids and raw_ids[-1] == eos_id:
                    raw_ids.pop()
                    handled.append("strip_eos")
            text_raw = self.dest.decode_ids(raw_ids, skip_special=False)

        # Strip destination trailing EOS text if emitted as literal marker.
        if strip_eos and self.dest.eos_token and text_raw.endswith(self.dest.eos_token):
            text_raw = text_raw[: -len(self.dest.eos_token)]
            handled.append("strip_eos_text")

        # Apply explicit stop markers.
        earliest = None
        for mk in stop_markers:
            if not mk:
                continue
            idx = text_raw.find(mk)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx
        if earliest is not None:
            text_raw = text_raw[:earliest]
            handled.append("stop_marker")

        norm_text = _normalize(text_raw, self.normalization)
        out_ids = self._ordinary_ids(self.source, norm_text)
        reconstructed = self.source.decode_ids(out_ids, skip_special=False)
        roundtrip_exact = reconstructed == norm_text
        ratio = (len(out_ids) / src_len) if src_len else 1.0
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return TranslationTrace(
            direction="response_dst_to_src",
            source_name=self.dest.name,
            dest_name=self.source.name,
            source_fingerprint=self.dest.fingerprint,
            dest_fingerprint=self.source.fingerprint,
            map_version=selected.version,
            normalization=self.normalization,
            input_length=src_len,
            output_length=len(out_ids),
            token_expansion_ratio=ratio,
            alignment_spans=({"src_range": [0, src_len], "dst_len": len(out_ids), "mode": "reference"},),
            special_tokens_handled=tuple(handled),
            literal_specials_isolated=0,
            learned_rules_used=0,
            direct_reuses_verified=0,
            fallback_count=1 if src_len > 0 else 0,
            fallback_reasons=("reference_decode_reencode",) if src_len > 0 else (),
            collisions_avoided=0,
            template_applications=0,
            context_limit=self.context_limit,
            roundtrip_exact=roundtrip_exact,
            validation_ok=roundtrip_exact,
            latency_ms=latency_ms,
            output_ids=tuple(out_ids),
            output_text=reconstructed,
        )

    # ------------------------------------------------------------------ mapping discovery

    def discover_span_mappings(
        self,
        dev_texts: list[str],
        val_texts: list[str],
        *,
        version: str = "learned-v1",
        min_support: int = 2,
        activate_if_valid: bool = False,
    ) -> TokenMapVersion:
        """Discover recurring cross-tokenizer span mappings from approved dev traces.

        Validates every candidate rule against independent ``val_texts`` and the reference path.
        Rejects any rule with collisions or fidelity discrepancies.
        """
        if activate_if_valid:
            raise TranslationError("discovery cannot activate downstream translation")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", version):
            raise TranslationError("invalid translation map version")
        if version in self._versions or version.lower().startswith("ref-"):
            raise TranslationError(f"translation map version {version!r} is reserved or immutable")
        if type(min_support) is not int or min_support < 1:
            raise TranslationError("min_support must be a positive integer")
        self._preview_map(None)
        dev_texts = [_normalize(t, self.normalization) for t in dev_texts]
        val_texts = [_normalize(t, self.normalization) for t in val_texts]
        overlap = len(set(dev_texts).intersection(val_texts))
        counts: Counter[tuple[tuple[int, ...], tuple[int, ...], str, str]] = Counter()
        by_src_outputs: dict[tuple[int, ...], set[tuple[int, ...]]] = defaultdict(set)

        # Split dev texts on whitespace/word boundaries to find exact aligned spans.
        word_re = re.compile(r" ?\S+|\s+")
        for doc in dev_texts:
            pieces = word_re.findall(doc)
            for idx, piece in enumerate(pieces):
                s_ids = tuple(self._ordinary_ids(self.source, piece))
                d_ids = tuple(self._ordinary_ids(self.dest, piece))
                if not s_ids or not d_ids:
                    continue
                # Check that single-piece decode matches piece strictly.
                if self.source.decode_ids(list(s_ids)) != piece or self.dest.decode_ids(list(d_ids)) != piece:
                    continue
                boundary = "space_prefix" if piece.startswith(" ") else ("standalone" if idx == 0 else "any")
                counts[(s_ids, d_ids, piece, boundary)] += 1
                by_src_outputs[s_ids].add(d_ids)

        candidates: dict[tuple[int, ...], SpanRule] = {}
        collision_total = 0
        for (s_ids, d_ids, piece, boundary), sup in counts.items():
            if sup < min_support:
                continue
            n_outputs = len(by_src_outputs[s_ids])
            cols = n_outputs - 1
            if cols > 0:
                collision_total += cols
                continue
            if len(s_ids) == 1 and len(d_ids) == 1:
                kind = "direct_reuse" if self.verify_direct_reuse(s_ids[0], d_ids[0], piece) else "one_to_one"
            elif len(s_ids) == 1 and len(d_ids) > 1:
                kind = "one_to_many"
            elif len(s_ids) > 1 and len(d_ids) == 1:
                kind = "many_to_one"
            else:
                kind = "many_to_many"
            candidates[s_ids] = SpanRule(
                src_ids=s_ids,
                dst_ids=d_ids,
                decoded_text=piece,
                kind=kind,
                support_count=sup,
                context_boundary=boundary,
                collisions=0,
                validated=False,
            )

        # Validate every candidate independently on val_texts against the reference path.
        val_passed = 0
        val_failed = 0
        val_unobserved = 0
        validated_rules: dict[tuple[int, ...], SpanRule] = {}
        for s_ids, rule in candidates.items():
            ok = True
            observed = 0
            for vtext in val_texts:
                # Whenever this decoded span occurs in val_texts, verify standalone equality.
                if rule.decoded_text in vtext:
                    observed += 1
                    re_s = tuple(self._ordinary_ids(self.source, rule.decoded_text))
                    re_d = tuple(self._ordinary_ids(self.dest, rule.decoded_text))
                    if re_s != s_ids or re_d != rule.dst_ids:
                        ok = False
                        break
                    # Check context boundary inside full sentence encoding.
                    full_ref = self.dest.decode_ids(self.dest.encode_ordinary(vtext))
                    if full_ref != vtext:
                        ok = False
                        break
            if observed == 0:
                val_unobserved += 1
            elif ok:
                validated_rules[s_ids] = SpanRule(
                    src_ids=rule.src_ids,
                    dst_ids=rule.dst_ids,
                    decoded_text=rule.decoded_text,
                    kind=rule.kind,
                    support_count=rule.support_count,
                    context_boundary=rule.context_boundary,
                    collisions=0,
                    validated=True,
                )
                val_passed += 1
            else:
                val_failed += 1

        # Evaluate an immutable candidate without publishing it or changing reference state.
        stats = {
            "scope": "offline_codec_only",
            "dev_docs": len(dev_texts), "val_docs": len(val_texts),
            "dev_val_exact_overlap": overlap,
            "candidates_proposed": len(candidates), "collisions_rejected": collision_total,
            "rules_validated": val_passed, "rules_unobserved_in_val": val_unobserved,
            "rules_failed_validation": val_failed,
        }
        tm = TokenMapVersion(
            version=version, source_fingerprint=self.source.fingerprint,
            dest_fingerprint=self.dest.fingerprint, rules=validated_rules,
            max_src_len=max((len(k) for k in validated_rules), default=1),
            parent_version="ref-v1", contract_sha256=self.contract_record()["sha256"],
            stats=stats,
        )
        text_failures = id_failures = reverse_failures = 0
        for vt in val_texts:
            ref_ids = self._ordinary_ids(self.dest, vt)
            src_ids = self._ordinary_ids(self.source, vt)
            cand_ids, _ = self._translate_ordinary_ids(
                src_ids, self.source, self.dest, preview_map=tm,
            )
            cand_text = self.dest.decode_ids(cand_ids)
            if cand_text != vt:
                text_failures += 1
            if cand_ids != ref_ids:
                id_failures += 1
            reverse_ids = self._ordinary_ids(self.source, self.dest.decode_ids(ref_ids))
            if reverse_ids != src_ids or self.source.decode_ids(reverse_ids) != vt:
                reverse_failures += 1

        stats.update({
            "val_parity_failures": text_failures,
            "val_token_id_parity_failures": id_failures,
            "val_reverse_reference_failures": reverse_failures,
            "native_backend_parity": "UNVERIFIED",
            "qualified": bool(val_texts) and bool(validated_rules) and overlap == 0
                and val_failed == 0 and text_failures == 0 and id_failures == 0
                and reverse_failures == 0,
        })
        tm = replace(tm, stats=stats)
        self._versions[version] = tm
        return tm


class StreamTranslator:
    """Chunk-safe incremental streaming translator.

    Holds back incomplete UTF-8 byte sequences and partial control-token prefixes across
    chunk boundaries so streamed reconstruction matches non-streamed reconstruction identically.
    """

    def __init__(self, stop_markers: tuple[str, ...] = (), *, control_tokens: tuple[str, ...] = ()):
        self.stop_markers = tuple(m for m in stop_markers if m)
        self.control_tokens = tuple(t for t in control_tokens if t)
        self._utf8_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""
        self._stopped = False
        self._max_prefix = max([len(m) for m in self.stop_markers + self.control_tokens] + [1]) - 1

    def feed_bytes(self, chunk: bytes) -> str:
        if self._stopped or not chunk:
            return ""
        decoded = self._utf8_dec.decode(chunk, final=False)
        return self._process(decoded, final=False)

    def feed_text(self, chunk: str) -> str:
        if self._stopped or not chunk:
            return ""
        return self._process(chunk, final=False)

    def flush(self) -> str:
        if self._stopped:
            return ""
        tail = self._utf8_dec.decode(b"", final=True)
        return self._process(tail, final=True)

    def _process(self, text: str, *, final: bool) -> str:
        self._buf += text
        # Check for complete stop markers.
        earliest = None
        for mk in self.stop_markers:
            idx = self._buf.find(mk)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx
        if earliest is not None:
            out = self._buf[:earliest]
            self._buf = ""
            self._stopped = True
            return out

        if final or self._max_prefix <= 0:
            out = self._buf
            self._buf = ""
            return out

        # Hold back only the minimal suffix that could start a stop/control marker.
        hold = 0
        for mk in self.stop_markers + self.control_tokens:
            limit = min(len(mk) - 1, len(self._buf))
            for k in range(limit, hold, -1):
                if mk.startswith(self._buf[-k:]):
                    hold = k
                    break
        if hold > 0:
            out = self._buf[:-hold]
            self._buf = self._buf[-hold:]
            return out
        out = self._buf
        self._buf = ""
        return out
