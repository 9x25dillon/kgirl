"""SoBinLex-AI (gods-eye-view @ 92b3ca73) architecture contracts adapted for FboY.

Clean-room Python implementation of the MIT-licensed runtime governance patterns from
``~/SoBinLex-AI/gods-eye-view`` (no third-party datasets, models, or UI code):

1. Honest feed-state & provenance envelope (``src/data/feedState.js``, ``layerSnapshot.js``).
2. Non-churning tracked entity context store (``src/data/contextStore.js``).
3. Explicit-intent context mode transactions & safe restore (``src/contextModePolicy.js``).
4. Model-free fast world packet (``src/agent/worldPacket.js``).
5. Deterministic 4-phase lifecycle with reverse ``defer`` cleanup (``src/app/application.js``).
6. Bounded, versioned, non-executing scene/manifest validator (``docs/SCENE-DOCUMENT.md``).

Zero randomness is introduced; zero existing ``BasinThresholds`` or F0-F5 APIs are weakened.
Intelligence, competence, trust, and authority remain independent: capability never grants
authority, and stale/degraded/unavailable subsystems can never be narrated as live.
"""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

from . import FboyError
from .addressing import Address
from .self_model import SelfModel

SOBINLEX_SOURCE_REPO = "https://github.com/StevenLeakeOfficial/SoBinLex-AI"
SOBINLEX_SOURCE_COMMIT = "92b3ca7383dfae32a669ef86e9b5c260ac4c252b"
SOBINLEX_SOURCE_LICENSE = (
    "MIT (source architecture patterns only; third-party bundled datasets/models excluded)"
)


class ProvenanceError(FboyError):
    """Raised when a summary or payload violates its feed-provenance contract."""


class ContextModeError(FboyError):
    """Raised when a context-mode transition violates isolation or origin rules."""


class SceneDocumentError(FboyError):
    """Raised when a versioned FboY scene/manifest document fails bounded validation."""

    def __init__(self, message: str, *, path: str = "$"):
        super().__init__(f"{path}: {message}")
        self.path = path


class FboyCleanupAggregateError(FboyError):
    """Raised when one or more lifecycle cleanup callbacks fail."""

    def __init__(self, message: str, errors: Sequence[BaseException]):
        super().__init__(f"{message} ({len(errors)} error(s))")
        self.errors = tuple(errors)


# ---------------------------------------------------------------------------
# 1. Honest feed-state & provenance envelope (feedState.js / layerSnapshot.js)
# ---------------------------------------------------------------------------

LAYER_FEED_STATES: tuple[str, ...] = (
    "nominal",
    "loading",
    "degraded",
    "stale",
    "partial",
    "fallback",
    "unavailable",
)

LAYER_FEED_STATE_LABELS: Mapping[str, str] = {
    "nominal": "ON",
    "loading": "LOADING",
    "degraded": "DEGRADED",
    "stale": "STALE",
    "partial": "PARTIAL",
    "fallback": "FALLBACK",
    "unavailable": "UNAVAILABLE",
}

SNAPSHOT_FEED_STATES: tuple[str, ...] = (*LAYER_FEED_STATES, "off")

# Lower rank is more severe: a healthy neighbor never hides a degraded/stale/unavailable feed.
FEED_STATE_SEVERITY: Mapping[str, int] = {
    "unavailable": 0,
    "loading": 1,
    "degraded": 2,
    "stale": 3,
    "fallback": 4,
    "partial": 5,
    "nominal": 6,
    "off": 7,
}

GUIDANCE_STATUSES: frozenset[str] = frozenset({"zoom_in", "search_required", "awaiting_input"})


def _snapshot_error(stats: Mapping[str, Any]) -> str | None:
    err = stats.get("error") or stats.get("lastError") or stats.get("managerRefreshError")
    if err is None or err == "":
        return None
    return str(err)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def classify_layer_feed_state(stats: Mapping[str, Any] | None = None) -> str:
    """Normalize heterogeneous subsystem stats into one honest feed-state string."""
    state = stats if isinstance(stats, Mapping) else {}
    status_raw = state.get("status")
    status = status_raw.lower() if isinstance(status_raw, str) else ""
    source_text = f"{state.get('source') or ''} {state.get('coverage') or ''}".lower()
    has_explicit_fallback = isinstance(state.get("fallback"), bool)
    count_val = state.get("count")
    has_prior_data = (_is_finite_number(count_val) and count_val > 0) or bool(state.get("lastUpdate"))
    presented_error = _snapshot_error(state)

    if status in {"unavailable", "offline", "down", "error"}:
        return "unavailable"
    if (
        (presented_error or state.get("unavailable") is True or state.get("available") is False)
        and not has_prior_data
        and status not in GUIDANCE_STATUSES
    ):
        return "unavailable"
    if state.get("loading"):
        return "loading"
    # Guidance states are normal operation, except a stale cache still reads STALE.
    if status in GUIDANCE_STATUSES:
        return "stale" if state.get("stale") else "nominal"
    if (
        state.get("fallback") is True
        or status == "fallback"
        or state.get("mode") == "sim"
        or "fallback" in source_text
        or (not has_explicit_fallback and "synthetic" in source_text)
    ):
        return "fallback"
    if state.get("stale") or status == "stale":
        return "stale"
    if (
        state.get("degraded")
        or presented_error
        or state.get("unavailable") is True
        or state.get("available") is False
    ):
        return "degraded"
    if state.get("partial") is True:
        return "partial"
    return "nominal"


def snapshot_age_sec(last_update_ms: Any, now_ms: float | None = None) -> int | None:
    """Non-negative whole seconds elapsed since ``last_update_ms``, or None if unknown."""
    if not _is_finite_number(last_update_ms) or last_update_ms <= 0:
        return None
    clock = now_ms if _is_finite_number(now_ms) else time.time() * 1000.0
    return max(0, int((clock - float(last_update_ms)) // 1000))


def snapshot_age_label(last_update_ms: Any, now_ms: float | None = None) -> str | None:
    sec = snapshot_age_sec(last_update_ms, now_ms)
    if sec is None:
        return None
    if sec < 5:
        return "just now"
    if sec < 60:
        return f"{sec}s ago"
    if sec < 3600:
        return f"{sec // 60}m ago"
    return f"{sec // 3600}h ago"


def worst_feed_state(states: Iterable[str | None]) -> str | None:
    """Return the most severe recognized feed state (lowest rank)."""
    worst: str | None = None
    worst_rank = math.inf
    for state in states:
        if state not in FEED_STATE_SEVERITY:
            continue
        rank = FEED_STATE_SEVERITY[state]
        if rank < worst_rank:
            worst = state
            worst_rank = rank
    return worst


def layer_snapshot(layer: Mapping[str, Any] | None = None, *, now_ms: float | None = None) -> dict[str, Any]:
    """Produce one honest subsystem snapshot. Disabled layers always report ``feedState='off'``."""
    raw = layer if isinstance(layer, Mapping) else {}
    stats = raw.get("stats") if isinstance(raw.get("stats"), Mapping) else {}
    source_val = str(stats.get("source") or raw.get("source") or "").strip() or None
    enabled = bool(raw.get("enabled"))
    count_raw = stats.get("count")
    count = int(count_raw) if _is_finite_number(count_raw) else 0
    last_raw = stats.get("lastUpdate")
    last_update = float(last_raw) if _is_finite_number(last_raw) else None
    feed_state = classify_layer_feed_state({**stats, "source": source_val}) if enabled else "off"
    layer_id = raw.get("id") or raw.get("layerKey") or None
    name = raw.get("name") or raw.get("label") or layer_id
    return {
        "id": layer_id,
        "name": name,
        "enabled": enabled,
        "feedState": feed_state,
        "source": source_val,
        "count": count,
        "lastUpdate": last_update,
        "ageSec": snapshot_age_sec(last_update, now_ms),
        "ageLabel": snapshot_age_label(last_update, now_ms),
        "error": _snapshot_error(stats),
    }


def layer_snapshots(layers: Sequence[Mapping[str, Any]], *, now_ms: float | None = None) -> list[dict[str, Any]]:
    return [layer_snapshot(layer, now_ms=now_ms) for layer in layers]


def feed_provenance_note(layers: Sequence[Mapping[str, Any]], overall: str | None) -> str:
    """Mechanical honesty note preventing callers from narrating stale/off feeds as live."""
    if not overall:
        return "No layer snapshot is attached. Do not invent a feed-state or a count."
    if overall == "nominal":
        return "Queried enabled layers are nominal. Still name the count scope; do not claim full coverage."
    if overall == "off":
        names = ", ".join(str(s.get("name") or s.get("id")) for s in layers if s.get("name") or s.get("id"))
        label = names or "the requested layer"
        return f"{label} is off. Do not invent a count; say the layer is off and offer to enable it."
    flagged = [
        s for s in layers if s.get("feedState") and s.get("feedState") not in {"nominal", "off"}
    ]
    bits: list[str] = []
    for s in flagged:
        extras = [str(x) for x in (s.get("source"), s.get("ageLabel"), s.get("error")) if x]
        suffix = f" ({', '.join(extras)})" if extras else ""
        bits.append(f"{s.get('name') or s.get('id')} is {str(s['feedState']).upper()}{suffix}")
    body = "; ".join(bits) if bits else f"{overall.upper()} feed"
    if overall == "partial":
        return f"{body}. Narrate that coverage is incomplete with any count; do not claim full coverage."
    return f"{body}. Narrate that provenance with any count; do not describe this as live."


def feed_provenance_envelope(
    snapshots: Sequence[Mapping[str, Any]],
    *,
    now_ms: float | None = None,
) -> dict[str, Any]:
    """Stamp worst-case provenance envelope over subsystem snapshots or raw layer rows."""
    layers = [
        dict(entry)
        if isinstance(entry, Mapping) and isinstance(entry.get("feedState"), str)
        else layer_snapshot(entry, now_ms=now_ms)
        for entry in snapshots
    ]
    active = [s for s in layers if s.get("feedState") and s["feedState"] != "off"]
    overall = worst_feed_state(s.get("feedState") for s in active) or ("off" if layers else None)
    return {
        "overall": overall,
        "layers": layers,
        "note": feed_provenance_note(layers, overall),
    }


def provenance_tag(envelope: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return ``{'state': overall, 'names': [...]}`` for non-nominal envelopes (top 2 worst)."""
    if not isinstance(envelope, Mapping):
        return None
    overall = envelope.get("overall")
    if not overall or overall in {"nominal", "off"}:
        return None
    flagged = [
        s
        for s in (envelope.get("layers") or ())
        if isinstance(s, Mapping) and s.get("feedState") in FEED_STATE_SEVERITY
        and s["feedState"] not in {"nominal", "off"}
    ]
    flagged.sort(key=lambda s: FEED_STATE_SEVERITY[str(s["feedState"])])
    names = [str(s.get("name") or s.get("id") or "LAYER") for s in flagged[:2]]
    return {"state": str(overall), "names": names}


def provenance_line(
    text: str,
    tag: Mapping[str, Any] | None,
    *,
    state_label: Callable[[str], str] = str.upper,
    layer_label: Callable[[str], str] = str.upper,
) -> str:
    """Format ``STATE | text | LAYERS`` so narrow readouts never clip the state."""
    if not tag:
        return text
    parts = [state_label(str(tag["state"])), text, "/".join(layer_label(str(n)) for n in tag.get("names") or ())]
    return " | ".join(p for p in parts if p)


def summary_matches_provenance(
    response: Mapping[str, Any] | None,
    provenance: Mapping[str, Any] | None,
) -> bool:
    """Require exact ``feedState`` agreement for any warning (non-nominal, non-off) envelope."""
    state = provenance.get("overall") if isinstance(provenance, Mapping) else None
    if not state or state in {"nominal", "off"}:
        return True
    return isinstance(response, Mapping) and response.get("feedState") == state


# ---------------------------------------------------------------------------
# 2. Non-churning entity context store (contextStore.js)
# ---------------------------------------------------------------------------

class EntityContextStore:
    """Selection store that refreshes tracked subjects in place without stealing focus."""

    def __init__(self) -> None:
        self.entities: dict[str, dict[str, Any]] = {}
        self.selected_entity_id: str | None = None
        self.selected_at_ms: float | None = None
        self.events: list[dict[str, Any]] = []

    def _now(self, now_ms: float | None) -> float:
        return float(now_ms) if _is_finite_number(now_ms) else time.time() * 1000.0

    def register(
        self,
        entity_id: str,
        metadata: Mapping[str, Any],
        *,
        now_ms: float | None = None,
    ) -> dict[str, Any] | None:
        if not entity_id:
            return None
        record = {
            **dict(metadata),
            "id": str(entity_id),
            "updatedAt": self._now(now_ms),
        }
        self.entities[str(entity_id)] = record
        return dict(record)

    def select(self, entity_id: str, *, now_ms: float | None = None) -> dict[str, Any] | None:
        if entity_id not in self.entities:
            return None
        self.selected_entity_id = str(entity_id)
        self.selected_at_ms = self._now(now_ms)
        record = dict(self.entities[self.selected_entity_id])
        self.events.append({"event": "entity_selected", "detail": record})
        return record

    def select_tracked(
        self,
        metadata: Mapping[str, Any],
        *,
        now_ms: float | None = None,
    ) -> dict[str, Any] | None:
        """Select a tracking layer's live subject, dropping any earlier record from that layer."""
        eid = str(metadata.get("id") or "").strip()
        layer_id = str(metadata.get("layerId") or "").strip()
        if not eid or not layer_id:
            return None
        for key in [k for k, rec in self.entities.items() if rec.get("layerId") == layer_id and k != eid]:
            del self.entities[key]
        record = self.register(eid, {**dict(metadata), "id": eid, "layerId": layer_id}, now_ms=now_ms)
        if record is None:
            return None
        self.selected_entity_id = eid
        self.selected_at_ms = record["updatedAt"]
        # Deliberately no entity_selected event: tracking layers own a separate notification lane.
        return record

    def refresh_tracked(
        self,
        metadata: Mapping[str, Any],
        *,
        now_ms: float | None = None,
    ) -> dict[str, Any] | None:
        """Refresh a registered tracking subject in place WITHOUT reclaiming selection."""
        eid = str(metadata.get("id") or "").strip()
        layer_id = str(metadata.get("layerId") or "").strip()
        if not eid or not layer_id:
            return None
        existing = self.entities.get(eid)
        if existing is None or existing.get("layerId") != layer_id:
            return None
        return self.register(eid, {**dict(metadata), "id": eid, "layerId": layer_id}, now_ms=now_ms)

    def clear_tracked(self, layer_id: str) -> None:
        if not layer_id:
            return
        for key in [k for k, rec in self.entities.items() if rec.get("layerId") == layer_id]:
            del self.entities[key]
        if self.selected_entity_id and self.selected_entity_id not in self.entities:
            self.selected_entity_id = None
            self.selected_at_ms = None

    def clear_selected_for_layer(self, layer_id: str, *, evicted: bool = False) -> None:
        if not self.selected_entity_id:
            return
        rec = self.entities.get(self.selected_entity_id)
        if rec is not None and rec.get("layerId") == layer_id:
            self.selected_entity_id = None
            self.selected_at_ms = None
            self.events.append({
                "event": "entity_selection_cleared",
                "detail": {"layerId": layer_id, "reason": "evicted" if evicted else "deliberate"},
            })

    def remove_for_layer(self, layer_id: str, *, retain_ids: Iterable[str] = ()) -> None:
        keep = set(retain_ids)
        for key in [k for k, rec in self.entities.items() if rec.get("layerId") == layer_id and k not in keep]:
            del self.entities[key]
        if self.selected_entity_id and self.selected_entity_id not in self.entities:
            self.selected_entity_id = None
            self.selected_at_ms = None
            self.events.append({
                "event": "entity_selection_cleared",
                "detail": {"layerId": layer_id, "reason": "evicted"},
            })

    def get_selected(self, *, active_layer_ids: Iterable[str] | None = None) -> dict[str, Any] | None:
        if not self.selected_entity_id:
            return None
        rec = self.entities.get(self.selected_entity_id)
        if rec is None or rec.get("visible") is False:
            self.selected_entity_id = None
            self.selected_at_ms = None
            return None
        if active_layer_ids is not None and rec.get("layerId") not in set(active_layer_ids):
            self.selected_entity_id = None
            self.selected_at_ms = None
            return None
        return dict(rec)


# ---------------------------------------------------------------------------
# 3. Explicit-intent context mode transactions (contextModePolicy.js)
# ---------------------------------------------------------------------------

EXPLICIT_USER_INTENT_ORIGINS: frozenset[str] = frozenset({"user", "voice"})

CONTEXT_DEPENDENCIES: Mapping[str, frozenset[str]] = {
    "basin-execution": frozenset({"corner_0_execution", "kv_cache"}),
    "basin-modelling": frozenset({"corner_1_modelling", "kv_cache"}),
    "basin-observation": frozenset({"corner_2_self_observation", "self_model", "kv_cache"}),
    "isolated-eval": frozenset({"eval_sandbox"}),
}

CONTEXT_COMPANIONS: frozenset[str] = frozenset({"telemetry"})

CONTEXT_ENTRY_LAYER_IDS: frozenset[str] = frozenset({
    "corner_0_execution",
    "corner_1_modelling",
    "corner_2_self_observation",
    "eval_sandbox",
})

CONTEXT_MODE_VOICE_NAMES: Mapping[str, str] = {
    "basin-execution": "execution",
    "basin-modelling": "modelling",
    "basin-observation": "observation",
    "isolated-eval": "isolated-eval",
}

ISOLATED_MODE_BLOCK_TEMPLATE = (
    "isolated-eval isolates replay data. Exit the mode to enable {layer}."
)


def is_explicit_user_intent_origin(origin: str | None) -> bool:
    return origin in EXPLICIT_USER_INTENT_ORIGINS


def context_allowed_layer_ids(context_mode: str | None) -> frozenset[str]:
    deps = CONTEXT_DEPENDENCIES.get(context_mode or "", frozenset({"kv_cache"}))
    return deps | CONTEXT_COMPANIONS


def context_mode_word(internal_mode: str | None, *, empty_as: str | None = "off") -> str | None:
    """Translate internal context-mode IDs to public tool words without losing canonical IDs."""
    if not internal_mode:
        return empty_as
    return CONTEXT_MODE_VOICE_NAMES.get(internal_mode, internal_mode)


def with_context_mode_vocabulary(state: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Mirror internal IDs beside public mode words (recursing into nested context payloads)."""
    if not isinstance(state, Mapping):
        return None
    out = dict(state)
    for field_name, empty_as in (("mode", "off"), ("entering", None), ("priorMode", None)):
        if field_name in state:
            internal = state.get(field_name)
            out[field_name] = context_mode_word(internal, empty_as=empty_as)
            out[f"{field_name}Internal"] = internal
    for nested_key in ("context", "contextRollback"):
        nested = state.get(nested_key)
        if isinstance(nested, Mapping):
            out[nested_key] = with_context_mode_vocabulary(nested)
    return out


def context_layer_enable_block_reason(
    context_mode: str | None,
    layer_id: str,
    *,
    enabled: bool = True,
    layer_name: str | None = None,
) -> str | None:
    """Block unrelated live layers while ``isolated-eval`` is active (mirrors Space Missions)."""
    if context_mode != "isolated-eval" or not enabled:
        return None
    if layer_id in context_allowed_layer_ids("isolated-eval"):
        return None
    label = str(layer_name or layer_id or "that layer")
    return ISOLATED_MODE_BLOCK_TEMPLATE.replace("{layer}", label)


@dataclass
class ContextSnapshot:
    enabled_layer_ids: set[str]
    prior_address: Address | None = None
    user_added: set[str] = field(default_factory=set)
    user_removed: set[str] = field(default_factory=set)

    def restore_layer_ids(self) -> set[str]:
        return (self.enabled_layer_ids | self.user_added) - self.user_removed


class ContextModeCoordinator:
    """Owns explicit-intent context snapshots, isolation guards, and settle-gated observers."""

    def __init__(self) -> None:
        self.context_mode: str | None = None
        self.prior_mode: str | None = None
        self.entering: str | None = None
        self.changing: bool = False
        self.snapshot: ContextSnapshot | None = None
        self._settle_listeners: list[Callable[[dict[str, Any]], None]] = []

    def on_settle(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._settle_listeners.append(callback)

    def _publish_settled(self) -> None:
        state = self.get_state()
        for cb in list(self._settle_listeners):
            try:
                cb(state)
            except Exception:
                # Settle observers must never leave the coordinator stuck mid-transition.
                continue

    def settle_change(self, changing: bool = False) -> None:
        was_changing = self.changing
        self.changing = bool(changing)
        if was_changing and not self.changing:
            self._publish_settled()

    def get_state(self) -> dict[str, Any]:
        return {
            "mode": self.context_mode,
            "entering": self.entering,
            "priorMode": self.prior_mode,
            "changing": self.changing,
            "hasSnapshot": self.snapshot is not None,
        }

    def enter_mode(
        self,
        mode: str,
        current_enabled_layer_ids: Iterable[str],
        *,
        origin: str,
        prior_address: Address | None = None,
        restoring_layer_ids: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        if mode not in CONTEXT_DEPENDENCIES:
            raise ContextModeError(f"unknown context mode: {mode!r}")
        was_changing = self.changing
        self.changing = True
        self.entering = mode
        captured = False
        try:
            # Only explicit user/voice transitions capture or replace the pre-entry snapshot.
            if is_explicit_user_intent_origin(origin) and self.snapshot is None:
                base_layers = set(restoring_layer_ids if restoring_layer_ids is not None else current_enabled_layer_ids)
                base_layers.difference_update(CONTEXT_ENTRY_LAYER_IDS)
                self.snapshot = ContextSnapshot(enabled_layer_ids=base_layers, prior_address=prior_address)
                captured = True
            self.prior_mode = self.context_mode
            self.context_mode = mode
            self.entering = None
            return {
                "mode": mode,
                "modeWord": context_mode_word(mode),
                "snapshotCaptured": captured,
                "allowedLayers": sorted(context_allowed_layer_ids(mode)),
            }
        finally:
            self.entering = None
            self.settle_change(was_changing)

    def record_user_change(self, layer_id: str, enabled: bool, *, origin: str) -> bool:
        if self.snapshot is None or not is_explicit_user_intent_origin(origin):
            return False
        is_companion = layer_id in CONTEXT_COMPANIONS
        if enabled:
            if layer_id in CONTEXT_ENTRY_LAYER_IDS:
                return False
            effective = self.entering or self.context_mode
            if layer_id in context_allowed_layer_ids(effective) and not is_companion:
                return False
            self.snapshot.user_added.add(layer_id)
            if is_companion:
                self.snapshot.user_removed.discard(layer_id)
            return True
        removed_add = layer_id in self.snapshot.user_added
        self.snapshot.user_added.discard(layer_id)
        if is_companion:
            was_removed = layer_id in self.snapshot.user_removed
            self.snapshot.user_removed.add(layer_id)
            return removed_add or not was_removed
        return removed_add

    def should_exit_for_change(self, layer_id: str, enabled: bool, *, origin: str) -> bool:
        if enabled or self.context_mode is None or not is_explicit_user_intent_origin(origin):
            return False
        if layer_id in CONTEXT_COMPANIONS:
            return False
        return layer_id in CONTEXT_DEPENDENCIES.get(self.context_mode, frozenset())

    def check_enable_allowed(self, layer_id: str, *, layer_name: str | None = None) -> str | None:
        return context_layer_enable_block_reason(
            self.context_mode,
            layer_id,
            enabled=True,
            layer_name=layer_name,
        )

    def exit_and_restore(self) -> dict[str, Any]:
        was_changing = self.changing
        self.changing = True
        try:
            snap = self.snapshot
            restored_layers = sorted(snap.restore_layer_ids()) if snap is not None else []
            prior_address = snap.prior_address if snap is not None else None
            exited_mode = self.context_mode
            self.prior_mode = exited_mode
            self.context_mode = None
            self.snapshot = None
            return {
                "exitedMode": exited_mode,
                "restoredLayers": restored_layers,
                "priorAddress": prior_address.as_dict() if prior_address is not None else None,
            }
        finally:
            self.settle_change(was_changing)


# ---------------------------------------------------------------------------
# 4. Model-free fast world packet (worldPacket.js)
# ---------------------------------------------------------------------------

def build_default_fboy_layers(
    *,
    model: Any = None,
    self_model: SelfModel | None = None,
    kv_cache: Any = None,
    sidecar_stats: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Construct honest layer rows for FboY subsystems without fabricating live health."""
    raw_w = getattr(model, "address_weights", (1.0, 0.0, 0.0)) if model is not None else (0.0, 0.0, 0.0)
    if raw_w and isinstance(raw_w[0], (tuple, list)):
        weights = tuple(
            max(float(layer_w[i]) for layer_w in raw_w)
            for i in range(3)
        )
    else:
        weights = tuple(float(x) for x in raw_w)
    corner_specs = (
        ("corner_0_execution", "Execution Corner", 0),
        ("corner_1_modelling", "Modelling Corner", 1),
        ("corner_2_self_observation", "Observation Corner", 2),
    )
    layers: list[dict[str, Any]] = []
    for lid, name, idx in corner_specs:
        active = model is not None and weights[idx] > 0.0
        layers.append({
            "id": lid,
            "name": name,
            "enabled": active,
            "stats": {
                "source": "fboy-local-adapter",
                "count": 1 if model is not None else 0,
                "status": "nominal" if active else "off",
            },
        })
    layers.append({
        "id": "kv_cache",
        "name": "KV Cache",
        "enabled": kv_cache is not None,
        "stats": {
            "source": "fboy-kv-cache",
            "count": int(kv_cache.seq_len) if kv_cache is not None else 0,
            "status": "nominal" if kv_cache is not None else "unavailable",
        },
    })
    layers.append({
        "id": "self_model",
        "name": "Self Model E",
        "enabled": self_model is not None,
        "stats": {
            "source": "idempotent-projection-P",
            "count": 1 if self_model is not None else 0,
            "status": "nominal" if self_model is not None else "unavailable",
        },
    })
    if sidecar_stats is None:
        layers.append({
            "id": "flash1214_sidecar",
            "name": "Flash-1214 Sidecar",
            "enabled": False,
            "stats": {
                "source": "external-hotswap-lane",
                "count": 0,
                "unavailable": True,
                "error": "core weights not attached",
            },
        })
    else:
        layers.append({
            "id": "flash1214_sidecar",
            "name": "Flash-1214 Sidecar",
            "enabled": bool(sidecar_stats.get("enabled", True)),
            "stats": dict(sidecar_stats),
        })
    return layers


def build_fboy_world_packet(
    *,
    layers: Sequence[Mapping[str, Any]],
    address: Address | None = None,
    self_model: SelfModel | None = None,
    kv_cache: Any = None,
    coordinator: ContextModeCoordinator | None = None,
    context_store: EntityContextStore | None = None,
    now_ms: float | None = None,
) -> dict[str, Any]:
    """Model-free fast snapshot of FboY state with bounded enabled-only layers and provenance."""
    clock = float(now_ms) if _is_finite_number(now_ms) else time.time() * 1000.0
    enabled_rows = [row for row in layers if row.get("enabled")]
    all_snaps = layer_snapshots(layers, now_ms=clock)
    enabled_snaps = [snap for snap in all_snaps if snap["enabled"]]
    selected = (
        context_store.get_selected(active_layer_ids={r.get("id") for r in enabled_rows if r.get("id")})
        if context_store is not None
        else None
    )
    tracked = [selected] if selected is not None else []
    ctx_state = with_context_mode_vocabulary(coordinator.get_state()) if coordinator is not None else None

    return {
        "ok": True,
        "action": "get_fboy_world_packet",
        "address": address.as_dict() if address is not None else None,
        "context": ctx_state,
        "selfModel": self_model.report().as_dict() if self_model is not None else None,
        "kvCache": (
            {"seqLen": int(kv_cache.seq_len), "digest": kv_cache.digest()}
            if kv_cache is not None
            else None
        ),
        "tracked": tracked,
        "disabledLayerCount": len(layers) - len(enabled_rows),
        "layers": [
            {
                "id": snap["id"],
                "name": snap["name"],
                "enabled": snap["enabled"],
                "count": snap["count"],
                "error": snap["error"],
                "feedState": snap["feedState"],
                "source": snap["source"],
                "lastUpdate": snap["lastUpdate"],
            }
            for snap in enabled_snaps
        ],
        "feedProvenance": feed_provenance_envelope(enabled_snaps, now_ms=clock),
    }


# ---------------------------------------------------------------------------
# 5. Deterministic 4-phase lifecycle with reverse defer cleanup (application.js)
# ---------------------------------------------------------------------------

APP_START_ORDER: tuple[str, ...] = ("basin", "addressing", "telemetry", "tools")
# Addressing cancels pending mode restores while telemetry and basin remain alive.
APP_STOP_ORDER: tuple[str, ...] = ("tools", "addressing", "telemetry", "basin")


@dataclass(frozen=True)
class AppState:
    status: str
    phase: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "phase": self.phase}


class FboyApplication:
    """Lifecycle controller mirroring ``createApplication`` with reverse LIFO cleanup."""

    def __init__(
        self,
        *,
        create_basin: Callable[..., Any],
        create_addressing: Callable[..., Any],
        create_telemetry: Callable[..., Any],
        create_tools: Callable[..., Any],
    ) -> None:
        self._factories: dict[str, Callable[..., Any]] = {
            "basin": create_basin,
            "addressing": create_addressing,
            "telemetry": create_telemetry,
            "tools": create_tools,
        }
        for phase in APP_START_ORDER:
            if not callable(self._factories[phase]):
                raise TypeError(f"missing callable constructor for phase {phase!r}")
        self._abort_event = threading.Event()
        self._cleanups: dict[str, list[Callable[[], Any]]] = {p: [] for p in APP_START_ORDER}
        self._components: dict[str, Any] = {}
        self._listeners: list[Callable[[AppState], None]] = []
        self._state = AppState(status="created", phase=None)
        self._started = False
        self._destroyed = False
        self._cleaned = False

    def _publish(self, status: str, phase: str | None = None) -> None:
        self._state = AppState(status=status, phase=phase)
        for listener in list(self._listeners):
            try:
                listener(self._state)
            except Exception:
                # Observer faults never break startup or teardown.
                continue

    def _run_cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        errors: list[BaseException] = []
        for phase in APP_STOP_ORDER:
            stack = self._cleanups[phase]
            while stack:
                cb = stack.pop()
                try:
                    cb()
                except BaseException as exc:
                    errors.append(exc)
            self._components.pop(phase, None)
        if errors:
            raise FboyCleanupAggregateError("FboY application cleanup failed", errors)

    def get_state(self) -> AppState:
        return self._state

    def get_components(self) -> dict[str, Any]:
        return dict(self._components)

    def subscribe(self, listener: Callable[[AppState], None]) -> Callable[[], None]:
        if not callable(listener):
            raise TypeError("expected a callable state listener")
        if self._state.status == "destroyed":
            return lambda: None
        self._listeners.append(listener)
        try:
            listener(self._state)
        except Exception:
            pass

        def _unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return _unsubscribe

    def start(self) -> dict[str, Any]:
        if self._destroyed:
            raise RuntimeError("FboY application has been destroyed")
        if self._started:
            return self.get_components()
        self._started = True
        try:
            for phase in APP_START_ORDER:
                if self._abort_event.is_set():
                    raise RuntimeError("startup aborted")
                self._publish("starting", phase)
                accepting = True

                def _defer(dispose: Callable[[], Any], _phase: str = phase) -> None:
                    if not accepting or not callable(dispose):
                        raise TypeError("register cleanup only during component construction")
                    self._cleanups[_phase].append(dispose)

                try:
                    self._components[phase] = self._factories[phase](
                        components=self.get_components(),
                        abort_event=self._abort_event,
                        defer=_defer,
                    )
                finally:
                    accepting = False
                if self._abort_event.is_set():
                    raise RuntimeError("startup aborted")
            self._publish("ready")
            return self.get_components()
        except BaseException as exc:
            self._abort_event.set()
            failure: BaseException = exc
            try:
                self._run_cleanup()
            except BaseException as cleanup_exc:
                failure = FboyCleanupAggregateError(
                    "FboY application startup and cleanup failed",
                    [exc, cleanup_exc],
                )
            if not self._destroyed:
                self._publish("failed")
            raise failure

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        self._abort_event.set()
        self._publish("destroying")
        try:
            self._run_cleanup()
            self._publish("destroyed")
        except BaseException:
            self._publish("failed")
            raise
        finally:
            self._listeners.clear()


# ---------------------------------------------------------------------------
# 6. Bounded, versioned, non-executing document validator (SCENE-DOCUMENT.md)
# ---------------------------------------------------------------------------

FBOY_SCENE_DOCUMENT_VERSION = 1

FBOY_SCENE_LIMITS: Mapping[str, int] = {
    "max_bytes": 5 * 1024 * 1024,
    "max_scenes": 256,
    "max_entries_per_collection": 10_000,
    "max_depth": 24,
    "max_visited_values": 200_000,
    "max_string_chars": 65_536,
    "max_id_chars": 256,
    "max_title_chars": 4_096,
    "max_digit_depth": 64,
}

FORBIDDEN_DOCUMENT_KEYS: frozenset[str] = frozenset({"__proto__", "constructor", "prototype"})
_ROOT_KEYS = frozenset({"version", "createdAt", "updatedAt", "scenes"})
_SCENE_KEYS = frozenset({"id", "title", "address", "mode", "layers", "thresholds", "notes"})


def _check_json_tree(value: Any, path: str, depth: int, counter: list[int]) -> None:
    counter[0] += 1
    if counter[0] > FBOY_SCENE_LIMITS["max_visited_values"]:
        raise SceneDocumentError(
            f"exceeds max visited values ({FBOY_SCENE_LIMITS['max_visited_values']})",
            path=path,
        )
    if depth > FBOY_SCENE_LIMITS["max_depth"]:
        raise SceneDocumentError(
            f"exceeds max nesting depth ({FBOY_SCENE_LIMITS['max_depth']})",
            path=path,
        )
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise SceneDocumentError("numeric values must be finite", path=path)
        return
    if isinstance(value, str):
        if len(value) > FBOY_SCENE_LIMITS["max_string_chars"]:
            raise SceneDocumentError(
                f"string exceeds {FBOY_SCENE_LIMITS['max_string_chars']} chars",
                path=path,
            )
        return
    if isinstance(value, list):
        if len(value) > FBOY_SCENE_LIMITS["max_entries_per_collection"]:
            raise SceneDocumentError(
                f"array exceeds {FBOY_SCENE_LIMITS['max_entries_per_collection']} entries",
                path=path,
            )
        for idx, item in enumerate(value):
            _check_json_tree(item, f"{path}[{idx}]", depth + 1, counter)
        return
    if isinstance(value, dict):
        if len(value) > FBOY_SCENE_LIMITS["max_entries_per_collection"]:
            raise SceneDocumentError(
                f"object exceeds {FBOY_SCENE_LIMITS['max_entries_per_collection']} entries",
                path=path,
            )
        for key, child in value.items():
            if not isinstance(key, str):
                raise SceneDocumentError("object keys must be strings", path=path)
            if key in FORBIDDEN_DOCUMENT_KEYS:
                raise SceneDocumentError(f"forbidden prototype key {key!r}", path=f"{path}.{key}")
            if len(key) > FBOY_SCENE_LIMITS["max_id_chars"]:
                raise SceneDocumentError(
                    f"field name exceeds {FBOY_SCENE_LIMITS['max_id_chars']} chars",
                    path=f"{path}.{key}",
                )
            _check_json_tree(child, f"{path}.{key}", depth + 1, counter)
        return
    raise SceneDocumentError(f"unsupported JSON value type {type(value).__name__}", path=path)


def validate_fboy_scene_document(doc: Any) -> dict[str, Any]:
    """Validate a versioned FboY scene/manifest document without mutating active state."""
    if not isinstance(doc, dict):
        raise SceneDocumentError("document root must be an object", path="$")
    _check_json_tree(doc, "$", 0, [0])

    unknown_root = sorted(set(doc.keys()) - _ROOT_KEYS)
    if unknown_root:
        raise SceneDocumentError(f"unsupported root field(s): {unknown_root}", path="$")
    version = doc.get("version")
    if version != FBOY_SCENE_DOCUMENT_VERSION:
        raise SceneDocumentError(
            f"unsupported version {version!r}; expected {FBOY_SCENE_DOCUMENT_VERSION}",
            path="$.version",
        )
    scenes = doc.get("scenes")
    if not isinstance(scenes, list):
        raise SceneDocumentError("scenes must be an array", path="$.scenes")
    if len(scenes) > FBOY_SCENE_LIMITS["max_scenes"]:
        raise SceneDocumentError(
            f"too many scenes ({len(scenes)} > {FBOY_SCENE_LIMITS['max_scenes']})",
            path="$.scenes",
        )

    seen_ids: set[str] = set()
    for idx, scene in enumerate(scenes):
        sp = f"$.scenes[{idx}]"
        if not isinstance(scene, dict):
            raise SceneDocumentError("scene entry must be an object", path=sp)
        unknown = sorted(set(scene.keys()) - _SCENE_KEYS)
        if unknown:
            raise SceneDocumentError(f"unsupported scene field(s): {unknown}", path=sp)
        sid = scene.get("id")
        if not isinstance(sid, str) or not sid or len(sid) > FBOY_SCENE_LIMITS["max_id_chars"]:
            raise SceneDocumentError("id must be a non-empty bounded string", path=f"{sp}.id")
        if sid in seen_ids:
            raise SceneDocumentError(f"duplicate scene id {sid!r}", path=f"{sp}.id")
        seen_ids.add(sid)

        if "title" in scene:
            title = scene["title"]
            if not isinstance(title, str) or len(title) > FBOY_SCENE_LIMITS["max_title_chars"]:
                raise SceneDocumentError("title must be a bounded string", path=f"{sp}.title")

        if "mode" in scene and scene["mode"] is not None:
            if scene["mode"] not in CONTEXT_DEPENDENCIES:
                raise SceneDocumentError(f"unknown context mode {scene['mode']!r}", path=f"{sp}.mode")

        if "address" in scene and scene["address"] is not None:
            addr = scene["address"]
            if not isinstance(addr, dict):
                raise SceneDocumentError("address must be an object", path=f"{sp}.address")
            digits = addr.get("digits")
            if digits is not None:
                if (
                    not isinstance(digits, list)
                    or not digits
                    or len(digits) > FBOY_SCENE_LIMITS["max_digit_depth"]
                ):
                    raise SceneDocumentError("digits must be a non-empty bounded array", path=f"{sp}.address.digits")
                for di, d in enumerate(digits):
                    if type(d) is not int or d not in (0, 1, 2):
                        raise SceneDocumentError("base-3 digit must be 0, 1, or 2", path=f"{sp}.address.digits[{di}]")
            weights = addr.get("weights")
            if weights is not None:
                if not isinstance(weights, list) or len(weights) != 3:
                    raise SceneDocumentError("weights must be a 3-element array", path=f"{sp}.address.weights")
                total_w = 0.0
                for wi, w in enumerate(weights):
                    if not _is_finite_number(w) or w < 0.0 or w > 1.0:
                        raise SceneDocumentError("weight must be finite in [0, 1]", path=f"{sp}.address.weights[{wi}]")
                    total_w += float(w)
                if total_w > 1.0 + 1e-6:
                    raise SceneDocumentError(f"weight sum {total_w:.6f} exceeds 1.0", path=f"{sp}.address.weights")

        if "layers" in scene and scene["layers"] is not None:
            lmap = scene["layers"]
            if not isinstance(lmap, dict):
                raise SceneDocumentError("layers must be an object", path=f"{sp}.layers")
            for lname, lval in lmap.items():
                lp = f"{sp}.layers.{lname}"
                if isinstance(lval, bool):
                    continue
                if isinstance(lval, dict) and isinstance(lval.get("enabled"), bool):
                    if "params" in lval and not isinstance(lval["params"], dict):
                        raise SceneDocumentError("layer params must be an object", path=f"{lp}.params")
                    continue
                raise SceneDocumentError("layer entry must be boolean or {'enabled': bool, ...}", path=lp)

    return copy.deepcopy(doc)


def _reject_nonfinite_constant(token: str) -> Any:
    raise SceneDocumentError(f"non-finite JSON constant {token!r} is not allowed", path="$")


def parse_fboy_scene_document(text: str) -> dict[str, Any]:
    """Parse UTF-8 JSON with byte cap, rejecting non-finite constants and invalid schemas."""
    if not isinstance(text, str):
        raise SceneDocumentError("input must be a string", path="$")
    raw_bytes = len(text.encode("utf-8"))
    if raw_bytes > FBOY_SCENE_LIMITS["max_bytes"]:
        raise SceneDocumentError(
            f"document size {raw_bytes} B exceeds limit {FBOY_SCENE_LIMITS['max_bytes']} B",
            path="$",
        )
    try:
        parsed = json.loads(text, parse_constant=_reject_nonfinite_constant)
    except SceneDocumentError:
        raise
    except json.JSONDecodeError as exc:
        raise SceneDocumentError(f"invalid JSON: {exc.msg}", path="$") from exc
    return validate_fboy_scene_document(parsed)


def stringify_fboy_scene_document(doc: dict[str, Any]) -> str:
    """Validate and deterministically serialize a bounded FboY scene document."""
    clean = validate_fboy_scene_document(doc)
    encoded = json.dumps(clean, indent=2, sort_keys=True, allow_nan=False)
    raw_bytes = len(encoded.encode("utf-8"))
    if raw_bytes > FBOY_SCENE_LIMITS["max_bytes"]:
        raise SceneDocumentError(
            f"serialized size {raw_bytes} B exceeds limit {FBOY_SCENE_LIMITS['max_bytes']} B",
            path="$",
        )
    return encoded
