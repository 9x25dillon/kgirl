"""Frozen JSON schemas and lightweight validator for structured local-model outputs.

Used with Ollama's `format=` parameter (`Backend.complete(..., format=schema)`).
Callers always parse through `parse(text, schema)` and fall back to their existing
regex or `first_json` parser when `parse()` returns `None` (for example, when a
backend ignores `format=` or emits prose around JSON).

No `BUILD_VOTE` schema exists here: Builder voting (`Builder._agree`) stays 100%
deterministic (COMMON rule 8).
"""

from __future__ import annotations

import json
import re
from typing import Any

from .profiles import strip_think


_FENCE = re.compile(r"^```[ \t]*[A-Za-z0-9_-]*[ \t]*\n(.*?)\n```$", re.S)


INTENT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["ask", "task", "blast", "arch", "recall"]},
        "reason": {"type": "string"},
    },
    "required": ["intent"],
    "additionalProperties": False,
}


JEV_STEP: dict[str, Any] = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "minLength": 1},
        "target": {"type": ["integer", "null"]},
        "arg": {"type": ["string", "null"]},
    },
    "required": ["op"],
    "additionalProperties": False,
}


# Mirrors the 11-key object parsed by `kgirl.harness.mind.reflect.Reflection.parse`.
REFLECT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "title": {"type": "string"},
        "threads": {"type": "array", "items": {"type": "string"}},
        "commitments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "who": {"type": "string", "enum": ["kgirl", "user", ""]},
                },
                "required": ["text", "who"],
                "additionalProperties": False,
            },
        },
        "closed": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}},
        "facts": {"type": "array", "items": {"type": "string"}},
        "preferences": {"type": "array", "items": {"type": "string"}},
        "lessons": {"type": "array", "items": {"type": "string"}},
        "mistakes": {"type": "array", "items": {"type": "string"}},
        "feedback": {
            "type": "object",
            "additionalProperties": {"type": "string", "enum": ["positive", "negative", "none"]},
        },
    },
    "required": ["summary"],
    "additionalProperties": False,
}


OUTLINE: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "audience": {"type": "string"},
        "thesis": {"type": "string"},
        "sections": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "heading": {"type": "string", "minLength": 1},
                    "points": {"type": "array", "items": {"type": "string"}},
                    "words": {"type": "integer"},
                },
                "required": ["heading"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["title", "sections"],
    "additionalProperties": False,
}


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return False


def _in_enum(value: Any, allowed: list[Any]) -> bool:
    for item in allowed:
        if type(value) is bool or type(item) is bool:
            if type(value) is type(item) and value == item:
                return True
        elif value == item:
            return True
    return False


def _valid(value: Any, schema: dict[str, Any]) -> bool:
    expected = schema.get("type")
    if expected is not None:
        types = [expected] if isinstance(expected, str) else list(expected)
        if not any(_type_matches(value, t) for t in types):
            return False
    if "enum" in schema and not _in_enum(value, schema["enum"]):
        return False
    if isinstance(value, str):
        min_len = schema.get("minLength")
        if isinstance(min_len, int) and len(value) < min_len:
            return False
    elif isinstance(value, list):
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and len(value) < min_items:
            return False
        item_schema = schema.get("items")
        if isinstance(item_schema, dict) and not all(_valid(x, item_schema) for x in value):
            return False
    elif isinstance(value, dict):
        for req in schema.get("required", ()):
            if req not in value:
                return False
        props = schema.get("properties") or {}
        additional = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                if not _valid(v, props[k]):
                    return False
            elif additional is False:
                return False
            elif isinstance(additional, dict):
                if not _valid(v, additional):
                    return False
    return True


def parse(text: str, schema: dict[str, Any]) -> dict[str, Any] | None:
    """Parse `text` as JSON and lightly validate it against `schema`; return None on failure."""
    if not isinstance(text, str) or not isinstance(schema, dict):
        return None
    cleaned = strip_think(text).strip()
    if not cleaned:
        return None
    fenced = _FENCE.match(cleaned)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        obj = json.loads(cleaned)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    return obj if _valid(obj, schema) else None
