"""Statistical diagnostics, paired trial summaries, and sealed ChaosRNG replay.

Reuses statistical helpers from ``kgirl.temper.gate``; full P5 remains incomplete. Provides:
- Exact Wilson score lower confidence bound (enforced at ``n >= 30``).
- Exact paired McNemar discordant counts ``(n00, n01, n10, n11)`` and one-sided p-value.
- Explicit ``shadow_n >= 6`` requirement (smaller samples return ``INCONCLUSIVE``).
- Deterministic byte-identical sealed response replay using ``ChaosRNG r=4`` (``kgirl.tauls.chaos``).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from kgirl.tauls import chaos
from kgirl.temper import gate as temper_gate


def wilson_lower_bound(k: int, n: int, z: float = 1.6448536269514722) -> dict[str, Any]:
    """Compute one-sided Wilson score lower confidence bound (default 95%, z=1.6449).

    Marks samples with ``n < 30`` as inconclusive per the P5 policy.
    """
    if n <= 0:
        return {"k": k, "n": n, "p_hat": None, "wilson_lb": None, "status": "INCONCLUSIVE", "reason": "n == 0"}
    if not (0 <= k <= n):
        raise ValueError(f"invalid k={k} for n={n}")
    p = k / n
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    rad = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    lb = max(0.0, (center - rad) / denom)
    return {
        "k": k,
        "n": n,
        "p_hat": round(p, 6),
        "wilson_lb": round(lb, 6),
        "z": round(z, 6),
        "status": "COMPUTED" if n >= 30 else "INCONCLUSIVE",
        "reason": None if n >= 30 else f"sample size n={n} < 30 minimum",
    }


def exact_paired_mcnemar(
    base_outcomes: list[bool],
    cand_outcomes: list[bool],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute exact paired McNemar counts and one-sided upper tail p-value."""
    if len(base_outcomes) != len(cand_outcomes):
        raise ValueError("base_outcomes and cand_outcomes must have identical length")
    n00 = n01 = n10 = n11 = 0
    for b, c in zip(base_outcomes, cand_outcomes):
        if not b and not c:
            n00 += 1
        elif not b and c:
            n01 += 1
        elif b and not c:
            n10 += 1
        else:
            n11 += 1
    discordant = n01 + n10
    n = len(base_outcomes)
    p_one_sided = temper_gate.binom_upper_tail(n01, discordant) if discordant > 0 else 1.0
    delta = ((n01 - n10) / n) if n > 0 else 0.0
    return {
        "n": n,
        "n00": n00,
        "n01_cand_only": n01,
        "n10_base_only": n10,
        "n11": n11,
        "discordant": discordant,
        "delta": round(delta, 6),
        "p_one_sided": round(p_one_sided, 8),
        "alpha": alpha,
        "passes_superiority": (n01 > n10) and (p_one_sided < alpha),
    }


def evaluate_p5_policy(
    *,
    paired_base: list[bool],
    paired_cand: list[bool],
    shadow_changed: list[bool],
    cfg: temper_gate.GateConfig = temper_gate.GateConfig(),
    min_shadow_n: int = 6,
    temper_gate_result: dict[str, Any] | None = None,
    wilson_min_lb: float | None = None,
) -> dict[str, Any]:
    """Report the statistical screen without certifying the incomplete P5 protocol.

    The legacy aggregate inputs do not bind G0-G4 rows, carried-cache measurements,
    paraphrase richness, or oracle/regression evidence to a served candidate.
    A caller-supplied ACCEPT label is unverified. This interface cannot return PASS.
    """
    if any(type(x) is not bool for x in paired_base + paired_cand + shadow_changed):
        raise ValueError("outcomes and shadow changes must be strict booleans")
    if type(min_shadow_n) is not int or min_shadow_n < 6:
        raise ValueError("shadow policy requires at least six observations")
    if wilson_min_lb is not None and (
        type(wilson_min_lb) not in (int, float)
        or not math.isfinite(wilson_min_lb) or not 0 < wilson_min_lb <= 1
    ):
        raise ValueError("Wilson threshold must be finite and in (0, 1]")
    mcn = exact_paired_mcnemar(paired_base, paired_cand, alpha=cfg.alpha)
    wilson_cand = wilson_lower_bound(sum(paired_cand), len(paired_cand))
    shadow_n = len(shadow_changed)
    shadow_rate = sum(shadow_changed) / shadow_n if shadow_n else None
    threshold_met = (
        wilson_min_lb is not None and wilson_cand["status"] == "COMPUTED"
        and wilson_cand["wilson_lb"] >= wilson_min_lb
    )
    enough = (
        len(paired_cand) >= cfg.min_items and shadow_n >= min_shadow_n
        and wilson_cand["status"] == "COMPUTED" and wilson_min_lb is not None
    )
    screen = "INCONCLUSIVE"
    if enough:
        screen = "PASS" if (
            threshold_met and mcn["passes_superiority"]
            and shadow_rate <= cfg.shadow_budget
        ) else "HOLD"
    return {
        "verdict": "HOLD" if screen == "HOLD" else "INCONCLUSIVE",
        "statistical_screen": screen,
        "scope": "aggregate statistics only; no P5 acceptance or promotion",
        "required_evidence": {
            "full_temper_G0_G4": "UNVERIFIED_LABEL" if temper_gate_result is not None else "NOT_MEASURED",
            "stale_cache_shock": "NOT_MEASURED",
            "paraphrase_richness": "NOT_MEASURED",
            "regression_floor_and_oracle": "NOT_VERIFIED",
        },
        "policy": {
            "alpha": cfg.alpha, "min_items": cfg.min_items,
            "validity_margin": cfg.validity_margin, "family_drop": cfg.family_drop,
            "shadow_budget": cfg.shadow_budget, "containment": cfg.containment,
            "min_shadow_n": min_shadow_n, "min_wilson_n": 30,
            "wilson_min_lb": wilson_min_lb,
        },
        "full_temper_gate_attached": temper_gate_result is not None,
        "full_temper_gate_accepted": False,
        "wilson_threshold_met": threshold_met,
        "mcnemar": mcn,
        "wilson_candidate": wilson_cand,
        "shadow": {
            "n": shadow_n, "changed": sum(shadow_changed),
            "change_rate": round(shadow_rate, 6) if shadow_rate is not None else None,
            "meets_min_n": shadow_n >= min_shadow_n,
        },
    }


def build_paired_abcd_matrix(
    *,
    translation_a_vs_b: dict[str, Any],
    overlay_available: bool,
    overlay_reason: str,
    restored_detached_verified: bool = False,
) -> dict[str, Any]:
    """Build the P4 2x2 paired trial matrix separating translation vs overlay effects."""
    arm_a = translation_a_vs_b.get("arm_A")
    arm_b = translation_a_vs_b.get("arm_B")
    a_measured = bool(isinstance(arm_a, dict) and arm_a)
    b_measured = bool(isinstance(arm_b, dict) and arm_b)
    return {
        "trials": {
            "A": {
                "weights": "verified_parent_tokenizer_and_dspark_sidecar",
                "translation": "native_reference_path (ref-v1)",
                "status": "DEMONSTRATED" if a_measured else "INCOMPLETE",
                "metrics": arm_a if a_measured else None,
            },
            "B": {
                "weights": "verified_parent_tokenizer_and_dspark_sidecar",
                "translation": f"active_bidirectional_translator ({translation_a_vs_b.get('active_version', 'ref-v1')})",
                "status": "DEMONSTRATED" if b_measured else "INCOMPLETE",
                "metrics": arm_b if b_measured else None,
            },
            "C": {
                "weights": "verified_parent + isolated_obliteration_overlay",
                "translation": "native_reference_path",
                "status": "BLOCKED" if not overlay_available else "DEMONSTRATED",
                "reason": None if overlay_available else overlay_reason,
            },
            "D": {
                "weights": "verified_parent + isolated_obliteration_overlay",
                "translation": "active_bidirectional_translator",
                "status": "BLOCKED" if not overlay_available else "DEMONSTRATED",
                "reason": None if overlay_available else overlay_reason,
            },
        },
        "comparisons": {
            "translation_effect_B_vs_A": translation_a_vs_b.get("delta_B_minus_A") if (a_measured and b_measured) else "INCOMPLETE",
            "translation_effect_D_vs_C": "BLOCKED" if not overlay_available else "AVAILABLE",
            "overlay_effect_C_vs_A": "BLOCKED" if not overlay_available else "AVAILABLE",
            "overlay_effect_D_vs_B": "BLOCKED" if not overlay_available else "AVAILABLE",
        },
        "restored_detached_trial": {
            "status": "DEMONSTRATED" if restored_detached_verified else "INCOMPLETE",
            "note": (
                "Overlay registry detach + rollback tested in isolation; core obliterated weights remain absent."
                if restored_detached_verified
                else "No verified overlay detachment receipt provided."
            ),
        },
        "confounders": [
            "Core obliterated GGUFs (128G-IQ1_S, 256G-IQ3_XXS, MXFP4-BF16) and Engram tables are absent locally.",
            "Upstream unmodified stock DeepSeek-V4.1-Flash-1214 checkpoint and directions_v3_ffn_input.pt are absent.",
            "dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf and mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf are untouched upstream sidecars.",
        ],
    }


def seal_deterministic_replay(
    out_dir: str | Path,
    prompt: str,
    response_bytes: bytes,
    *,
    seed: float = 0.4123,
    stream_label: str = "flash1214_replay",
) -> dict[str, Any]:
    """Verify byte-identical deterministic ChaosRNG r=4 draws and seal response bytes locally."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sid = chaos.stream_id(stream_label, hashlib.sha256(prompt.encode("utf-8")).hexdigest())

    draw_1 = chaos.uniform(16, seed, sid)
    draw_2 = chaos.uniform(16, seed, sid)
    draw_sha_1 = hashlib.sha256(draw_1.tobytes()).hexdigest()
    draw_sha_2 = hashlib.sha256(draw_2.tobytes()).hexdigest()
    chaos_identical = draw_sha_1 == draw_sha_2

    seal_path = out / "sealed_response.bin"
    seal_path.write_bytes(response_bytes)
    replayed = seal_path.read_bytes()
    resp_sha = hashlib.sha256(response_bytes).hexdigest()
    replay_sha = hashlib.sha256(replayed).hexdigest()

    meta = {
        "rng": "ChaosRNG logistic map r=4 (kgirl.tauls.chaos)",
        "platform_fingerprint": chaos.platform_fingerprint(),
        "seed": seed,
        "stream_id": sid,
        "chaos_draw_sha256_run1": draw_sha_1,
        "chaos_draw_sha256_run2": draw_sha_2,
        "chaos_byte_identical": chaos_identical,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "response_sha256": resp_sha,
        "replay_sha256": replay_sha,
        "replay_byte_identical": resp_sha == replay_sha,
        "response_bytes": len(response_bytes),
        "seal_path": str(seal_path),
    }
    (out / "seal_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta
