"""Strict closed-schema capability catalog and least-privilege surfaces for FboY.

Clean-room Python adaptation of ``src/tools/schema.js``, ``src/tools/catalog.js``,
``src/tools/surfaces.js``, and ``src/tools/functions.js`` from
``~/SoBinLex-AI/gods-eye-view`` (@ ``92b3ca73``).

Enforces the kgirl separation invariant:
- Unsupported JSON Schema keywords fail at definition time (no unenforced promises).
- Every tool declares its required services and surface visibility (``model`` / ``app``).
- Interceptors wrap every invocation outermost-first, including nested composite tool calls.
- Least-privilege surface views (``mcp``, ``voice``, ``app``, ``eval``) restrict authority
  independently of model capability.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import FboyError
from .addressing import Address
from .self_model import SelfModel
from .sobinlex import (
    SOBINLEX_SOURCE_COMMIT,
    SOBINLEX_SOURCE_LICENSE,
    SOBINLEX_SOURCE_REPO,
    ContextModeCoordinator,
    EntityContextStore,
    build_default_fboy_layers,
    build_fboy_world_packet,
    feed_provenance_envelope,
)

TOOL_ERROR_CODES: tuple[str, ...] = (
    "invalid_arguments",
    "unavailable",
    "unsupported",
    "malformed",
    "retry_later",
)

_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_VALID_KINDS = frozenset({"query", "action"})
_VALID_VISIBILITY = frozenset({"model", "app"})
_FORBIDDEN_PROP_KEYS = frozenset({"__proto__", "constructor", "prototype"})

SCHEMA_KEYWORDS: frozenset[str] = frozenset({
    "type",
    "description",
    "title",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "minimum",
    "maximum",
    "minLength",
    "maxLength",
    "pattern",
    "minItems",
    "maxItems",
    "default",
})

SCHEMA_TYPES: frozenset[str] = frozenset({
    "object",
    "array",
    "string",
    "number",
    "integer",
    "boolean",
})


class ToolError(FboyError):
    """Typed, caller-safe failure matching the closed SoBinLex tool error taxonomy."""

    def __init__(self, code: str, message: str, *, retry_after_seconds: int | None = None):
        if code not in TOOL_ERROR_CODES:
            raise ValueError(f"unknown tool error code: {code!r}")
        super().__init__(message)
        self.code = code
        self.retry_after_seconds = retry_after_seconds


def assert_supported_schema(schema: Any, path: str = "schema") -> None:
    """Reject unsupported schema keywords or types at tool-definition time."""
    if not isinstance(schema, Mapping):
        raise TypeError(f"{path} must be a mapping")
    for key in schema.keys():
        if key not in SCHEMA_KEYWORDS:
            raise TypeError(f"{path} uses unsupported keyword {key!r}")
    stype = schema.get("type")
    if stype not in SCHEMA_TYPES:
        raise TypeError(f"{path} has unsupported type {stype!r}")
    if "pattern" in schema:
        re.compile(str(schema["pattern"]))
    if "additionalProperties" in schema and type(schema["additionalProperties"]) is not bool:
        raise TypeError(f"{path}.additionalProperties must be bool")
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, Mapping):
            raise TypeError(f"{path}.properties must be a mapping")
        for name, child in props.items():
            assert_supported_schema(child, f"{path}.{name}")
    if "items" in schema:
        assert_supported_schema(schema["items"], f"{path}[]")


def _is_finite_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_value(schema: Mapping[str, Any], value: Any, path: str = "arguments") -> list[str]:
    """Validate ``value`` against the closed schema subset; return field-path problems."""
    problems: list[str] = []
    stype = schema["type"]

    if stype == "object":
        if not isinstance(value, Mapping):
            problems.append(f"{path} must be an object")
            return problems
        for req in schema.get("required") or ():
            if req not in value or value[req] is None:
                problems.append(f"{path} is missing {req}")
        props = schema.get("properties") or {}
        for name, child in value.items():
            if name in _FORBIDDEN_PROP_KEYS:
                problems.append(f"{path} uses forbidden key {name}")
            elif name in props:
                problems.extend(validate_value(props[name], child, f"{path}.{name}"))
            elif schema.get("additionalProperties") is False:
                problems.append(f"{path} has unknown property {name}")
    elif stype == "array":
        if not isinstance(value, list):
            problems.append(f"{path} must be an array")
            return problems
        if schema.get("minItems") is not None and len(value) < schema["minItems"]:
            problems.append(f"{path} must have at least {schema['minItems']} items")
        if schema.get("maxItems") is not None and len(value) > schema["maxItems"]:
            problems.append(f"{path} must have at most {schema['maxItems']} items")
        if "items" in schema:
            for idx, item in enumerate(value):
                problems.extend(validate_value(schema["items"], item, f"{path}[{idx}]"))
    elif stype == "string":
        if not isinstance(value, str):
            problems.append(f"{path} must be a string")
            return problems
        # Python str len counts Unicode codepoints, matching JSON Schema.
        if schema.get("minLength") is not None and len(value) < schema["minLength"]:
            problems.append(f"{path} must be at least {schema['minLength']} characters")
        if schema.get("maxLength") is not None and len(value) > schema["maxLength"]:
            problems.append(f"{path} must be at most {schema['maxLength']} characters")
        if "pattern" in schema and re.search(str(schema["pattern"]), value) is None:
            problems.append(f"{path} must match {schema['pattern']}")
    elif stype in {"number", "integer"}:
        if not _is_finite_real(value):
            problems.append(f"{path} must be a finite number")
            return problems
        if stype == "integer" and type(value) is not int:
            problems.append(f"{path} must be an integer")
        if schema.get("minimum") is not None and value < schema["minimum"]:
            problems.append(f"{path} must be at least {schema['minimum']}")
        if schema.get("maximum") is not None and value > schema["maximum"]:
            problems.append(f"{path} must be at most {schema['maximum']}")
    elif stype == "boolean":
        if type(value) is not bool:
            problems.append(f"{path} must be true or false")

    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path} must be one of {schema['enum']!r}")
    return problems


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    kind: str
    title: str
    description: str
    input_schema: Mapping[str, Any]
    requires: tuple[str, ...]
    read_only_hint: bool
    ui_visibility: tuple[str, ...]
    run: Callable[..., dict[str, Any]]
    annotations: Mapping[str, Any] = field(default_factory=dict)


def define_tool(
    *,
    name: str,
    kind: str = "query",
    title: str,
    description: str,
    input_schema: Mapping[str, Any],
    requires: Sequence[str] = (),
    ui_visibility: Sequence[str] = ("model",),
    annotations: Mapping[str, Any] | None = None,
    run: Callable[..., dict[str, Any]],
) -> ToolDefinition:
    """Validate and freeze a capability-scoped tool definition."""
    if not _TOOL_NAME_RE.match(str(name)):
        raise TypeError(f"invalid tool name: {name!r}")
    if kind not in _VALID_KINDS:
        raise TypeError(f"invalid tool kind: {kind!r}")
    if not isinstance(title, str) or not title:
        raise TypeError(f"{name} needs a non-empty title")
    if not isinstance(description, str) or not description:
        raise TypeError(f"{name} needs a non-empty description")
    assert_supported_schema(input_schema, f"{name}.input_schema")
    if input_schema.get("type") != "object":
        raise TypeError(f"{name}.input_schema must describe an object")
    req_tuple = tuple(requires)
    if any(not isinstance(k, str) for k in req_tuple):
        raise TypeError(f"{name}.requires must contain strings")
    vis_tuple = tuple(ui_visibility)
    if not vis_tuple or any(v not in _VALID_VISIBILITY for v in vis_tuple):
        raise TypeError(f"{name}.ui_visibility must list 'model' and/or 'app'")
    if not callable(run):
        raise TypeError(f"{name} needs a callable run()")
    return ToolDefinition(
        name=name,
        kind=kind,
        title=title,
        description=description,
        input_schema=copy.deepcopy(dict(input_schema)),
        requires=req_tuple,
        read_only_hint=(kind == "query"),
        ui_visibility=vis_tuple,
        run=run,
        annotations=dict(annotations or {}),
    )


class _NestedToolsView:
    def __init__(self, index: Mapping[str, ToolDefinition], invoke: Callable[..., dict[str, Any]], parent: str):
        self._index = index
        self._invoke = invoke
        self._parent = parent

    def has(self, name: str) -> bool:
        return name in self._index

    def call(self, name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return self._invoke(name, dict(args or {}), parent=self._parent)


class ToolCatalog:
    """Composed immutable tool catalog exposing only service-satisfied tools."""

    def __init__(
        self,
        available: Sequence[ToolDefinition],
        index: Mapping[str, ToolDefinition],
        invoke: Callable[..., dict[str, Any]],
    ) -> None:
        self._available = tuple(available)
        self._index = dict(index)
        self._invoke = invoke

    def list(self) -> list[ToolDefinition]:
        return list(self._available)

    def get(self, name: str) -> ToolDefinition | None:
        return self._index.get(name)

    def call(
        self,
        name: str,
        args: Mapping[str, Any] | None = None,
        *,
        cancelled: bool = False,
    ) -> dict[str, Any]:
        if cancelled:
            raise ToolError("unavailable", f"call to {name} was cancelled")
        return self._invoke(name, dict(args or {}), parent=None)


def compose_catalog(
    *,
    tools: Sequence[ToolDefinition],
    replace: Sequence[str] = (),
    services: Mapping[str, Any] | None = None,
    interceptors: Sequence[Callable[[dict[str, Any], Callable[[dict[str, Any]], dict[str, Any]]], dict[str, Any]]] = (),
) -> ToolCatalog:
    """Compose tools with supplied services and outermost-first interceptors."""
    svc = dict(services or {})
    replaceable = set(replace)
    by_name: dict[str, ToolDefinition] = {}
    for tool in tools:
        if tool.name in by_name and tool.name not in replaceable:
            raise TypeError(f"duplicate tool name: {tool.name}")
        by_name[tool.name] = tool
    for name in replaceable:
        if name not in by_name:
            raise TypeError(f"cannot replace unknown tool: {name}")

    available = [
        tool for tool in by_name.values() if all(svc.get(key) is not None for key in tool.requires)
    ]
    index = {tool.name: tool for tool in available}

    def _execute(call_ctx: dict[str, Any]) -> dict[str, Any]:
        tool: ToolDefinition = call_ctx["tool"]
        args = call_ctx["args"]
        problems = validate_value(tool.input_schema, args)
        if problems:
            raise ToolError("invalid_arguments", "; ".join(problems))
        result = tool.run(args, services=svc, tools=_NestedToolsView(index, _invoke, tool.name))
        if not isinstance(result, Mapping) or not isinstance(result.get("summary"), str) or not isinstance(result.get("data"), Mapping):
            raise TypeError(f"{tool.name} returned invalid summary/data envelope")
        return dict(result)

    chain = _execute
    for interceptor in reversed(interceptors):
        nxt = chain
        chain = lambda call_ctx, _ic=interceptor, _nxt=nxt: _ic(call_ctx, _nxt)

    def _invoke(name: str, args: dict[str, Any], *, parent: str | None) -> dict[str, Any]:
        tool = index.get(name)
        if tool is None:
            raise ToolError("unsupported", f"no tool named {name} is available")
        ctx: dict[str, Any] = {"tool": tool, "args": args}
        if parent is not None:
            ctx["parent"] = parent
        return chain(ctx)

    return ToolCatalog(available, index, _invoke)


# ---------------------------------------------------------------------------
# Least-privilege surfaces (surfaces.js) & function-calling adapter (functions.js)
# ---------------------------------------------------------------------------

SURFACES: tuple[str, ...] = ("mcp", "voice", "app", "eval")

TOOL_SURFACES: Mapping[str, Mapping[str, bool]] = {
    "panel_fboy_state": {"mcp": False, "voice": False, "eval": False, "app": True},
    "request_context_mode": {"eval": False},
}


def tools_for_surface(
    tools: Sequence[ToolDefinition],
    surface: str,
    overrides: Mapping[str, Mapping[str, bool]] | None = None,
) -> list[ToolDefinition]:
    """Filter tools allowed on ``surface``; unknown overrides fail closed."""
    if surface not in SURFACES:
        raise TypeError(f"unknown tool surface: {surface!r}")
    ov = overrides or {}
    names = {t.name for t in tools}
    for name, entry in ov.items():
        if name not in names:
            raise TypeError(f"unknown tool in override: {name!r}")
        for key in entry.keys():
            if key not in SURFACES:
                raise TypeError(f"unknown surface {key!r} for tool {name!r}")
    out: list[ToolDefinition] = []
    for tool in tools:
        flag = ov.get(tool.name, {}).get(surface)
        if flag is None:
            flag = TOOL_SURFACES.get(tool.name, {}).get(surface)
        if flag is None and "model" not in tool.ui_visibility and surface != "app":
            flag = False
        if flag is not False:
            out.append(tool)
    return out


def catalog_for_surface(
    catalog: ToolCatalog,
    surface: str,
    overrides: Mapping[str, Mapping[str, bool]] | None = None,
) -> ToolCatalog:
    """Least-privilege catalog view; composite tools still reach the full inner catalog."""
    allowed = tools_for_surface(catalog.list(), surface, overrides)
    allowed_set = {t.name for t in allowed}
    allowed_index = {t.name: t for t in allowed}

    def _invoke(name: str, args: dict[str, Any], *, parent: str | None) -> dict[str, Any]:
        if name not in allowed_set:
            raise ToolError("unsupported", f"tool {name} is not exposed on surface {surface}")
        return catalog.call(name, args)

    return ToolCatalog(allowed, allowed_index, _invoke)


def to_function_tools(
    tools: Sequence[ToolDefinition],
    *,
    exclude: Iterable[str] = (),
) -> list[dict[str, Any]]:
    skipped = set(exclude)
    return [
        {
            "type": "function",
            "name": tool.name,
            "description": tool.description,
            "parameters": copy.deepcopy(dict(tool.input_schema)),
        }
        for tool in tools
        if tool.name not in skipped
    ]


def to_function_output(name: str, result: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": True,
        "tool": name,
        "summary": result["summary"],
        "data": dict(result["data"]),
    }
    images = result.get("images")
    if isinstance(images, list) and images:
        out["images_omitted"] = len(images)
    return out


# ---------------------------------------------------------------------------
# Built-in FboY capability tools
# ---------------------------------------------------------------------------

def build_fboy_core_tools() -> tuple[ToolDefinition, ...]:
    """Canonical FboY read/control tool definitions."""

    def _run_world_packet(_args: Mapping[str, Any], *, services: Mapping[str, Any], tools: Any) -> dict[str, Any]:
        pkt = services["world_packet_fn"]()
        overall = pkt["feedProvenance"]["overall"]
        return {
            "summary": f"World packet captured ({len(pkt['layers'])} enabled layers, provenance={overall}).",
            "data": pkt,
        }

    def _run_feed_provenance(_args: Mapping[str, Any], *, services: Mapping[str, Any], tools: Any) -> dict[str, Any]:
        env = feed_provenance_envelope(services["layers_fn"]())
        return {"summary": env["note"], "data": env}

    def _run_self_model_report(_args: Mapping[str, Any], *, services: Mapping[str, Any], tools: Any) -> dict[str, Any]:
        rep = services["self_model"].report().as_dict()
        return {
            "summary": f"Self-model digest {rep['state_digest']} (tautology={rep['tautology']}).",
            "data": rep,
        }

    def _run_inspect_address(_args: Mapping[str, Any], *, services: Mapping[str, Any], tools: Any) -> dict[str, Any]:
        addr: Address = services["address_fn"]()
        d = addr.as_dict()
        return {
            "summary": f"Active base-3 address depth={d['effective_depth']}, weights={d['weights']}.",
            "data": d,
        }

    def _run_request_context_mode(args: Mapping[str, Any], *, services: Mapping[str, Any], tools: Any) -> dict[str, Any]:
        coord: ContextModeCoordinator = services["coordinator"]
        action = args["action"]
        origin = args["origin"]
        if action == "exit":
            res = coord.exit_and_restore()
            return {"summary": f"Exited mode {res['exitedMode']}.", "data": res}
        mode = args.get("mode")
        if not mode:
            raise ToolError("invalid_arguments", "mode is required when action='enter'")
        enabled = [row["id"] for row in services["layers_fn"]() if row.get("enabled") and row.get("id")]
        prior_addr = services["address_fn"]() if services.get("address_fn") is not None else None
        res = coord.enter_mode(mode, enabled, origin=origin, prior_address=prior_addr)
        return {"summary": f"Entered context mode {res['modeWord']} (snapshot={res['snapshotCaptured']}).", "data": res}

    def _run_panel_fboy_state(_args: Mapping[str, Any], *, services: Mapping[str, Any], tools: Any) -> dict[str, Any]:
        pkt = tools.call("get_fboy_world_packet", {})
        return {
            "summary": f"Panel snapshot ready (overall={pkt['data']['feedProvenance']['overall']}).",
            "data": {"panel": "fboy-status", "worldPacket": pkt["data"]},
        }

    return (
        define_tool(
            name="get_fboy_world_packet",
            kind="query",
            title="Get FboY World Packet",
            description="Return the model-free fast snapshot of active FboY layers, address, KV cache, and provenance.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            requires=("world_packet_fn",),
            run=_run_world_packet,
        ),
        define_tool(
            name="get_feed_provenance",
            kind="query",
            title="Get Feed Provenance",
            description="Return worst-case honest feed-state provenance across FboY subsystems.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            requires=("layers_fn",),
            run=_run_feed_provenance,
        ),
        define_tool(
            name="get_self_model_report",
            kind="query",
            title="Get Self-Model Report",
            description="Return read-only self-model E projection report (explicitly tagged tautology=True).",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            requires=("self_model",),
            run=_run_self_model_report,
        ),
        define_tool(
            name="inspect_address",
            kind="query",
            title="Inspect Base-3 Address",
            description="Inspect active base-3 convex mixture address digits, weights, and raw mass.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            requires=("address_fn",),
            run=_run_inspect_address,
        ),
        define_tool(
            name="request_context_mode",
            kind="action",
            title="Request Context Mode",
            description="Enter or exit a named FboY context mode with explicit-intent snapshot restoration.",
            input_schema={
                "type": "object",
                "required": ["action", "origin"],
                "properties": {
                    "action": {"type": "string", "enum": ["enter", "exit"]},
                    "mode": {
                        "type": "string",
                        "enum": ["basin-execution", "basin-modelling", "basin-observation", "isolated-eval"],
                    },
                    "origin": {"type": "string", "enum": ["user", "voice", "programmatic"]},
                },
                "additionalProperties": False,
            },
            requires=("coordinator", "layers_fn"),
            run=_run_request_context_mode,
        ),
        define_tool(
            name="panel_fboy_state",
            kind="query",
            title="Panel FboY State",
            description="App-only UI snapshot delegating to get_fboy_world_packet inside the full catalog.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            requires=("world_packet_fn",),
            ui_visibility=("app",),
            run=_run_panel_fboy_state,
        ),
    )


def compose_fboy_catalog(
    services: Mapping[str, Any],
    *,
    surface: str | None = None,
    interceptors: Sequence[Callable[[dict[str, Any], Callable[[dict[str, Any]], dict[str, Any]]], dict[str, Any]]] = (),
    surface_overrides: Mapping[str, Mapping[str, bool]] | None = None,
) -> ToolCatalog:
    """Compose canonical FboY tools, optionally filtered to a least-privilege surface."""
    base = compose_catalog(tools=build_fboy_core_tools(), services=services, interceptors=interceptors)
    if surface is None:
        return base
    return catalog_for_surface(base, surface, surface_overrides)


def build_sobinlex_integration_report(
    *,
    model: Any = None,
    address: Address | None = None,
    self_model: SelfModel | None = None,
    kv_cache: Any = None,
    sidecar_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a read-only integration report wiring all SoBinLex-AI contracts over FboY."""
    addr = address or Address.corner(0)
    coordinator = ContextModeCoordinator()
    store = EntityContextStore()
    layers = build_default_fboy_layers(
        model=model,
        self_model=self_model,
        kv_cache=kv_cache,
        sidecar_stats=sidecar_stats,
    )
    store.select_tracked({"id": "active-address", "layerId": "corner_0_execution", "weights": list(addr.weights)})
    packet_fn = lambda: build_fboy_world_packet(
        layers=layers,
        address=addr,
        self_model=self_model,
        kv_cache=kv_cache,
        coordinator=coordinator,
        context_store=store,
    )
    services: dict[str, Any] = {
        "world_packet_fn": packet_fn,
        "layers_fn": lambda: layers,
        "address_fn": lambda: addr,
        "coordinator": coordinator,
    }
    if self_model is not None:
        services["self_model"] = self_model
    full = compose_fboy_catalog(services)
    surface_inventory = {s: [t.name for t in catalog_for_surface(full, s).list()] for s in SURFACES}
    return {
        "schema": "kgirl.fboy.sobinlex_integration/v1",
        "source_repo": SOBINLEX_SOURCE_REPO,
        "source_commit": SOBINLEX_SOURCE_COMMIT,
        "source_license": SOBINLEX_SOURCE_LICENSE,
        "world_packet": full.call("get_fboy_world_packet")["data"],
        "full_feed_provenance": feed_provenance_envelope(layers),
        "surface_inventory": surface_inventory,
    }
