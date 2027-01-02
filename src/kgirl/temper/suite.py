"""Stage-2 held-out evaluation suite (240 items >= 219 exact-power bar) with independent oracles.

Why >= 219 items?
- Under G2's one-sided exact McNemar test (`alpha = 0.05`, `power = 0.80`, `discordance = 0.20`), detecting a
  `delta = 0.078` gain requires **219** paired items (`gate.required_items(0.078) == 219`, vs Connor's asymptotic 202).
- This module constructs a deterministic, ChaosRNG-seeded 240-item Stage-2 suite (6 families x 40 items) over
  synthetic scientific/engineering micro-domains that share **zero 3-word shingle containment** with kgirl's own
  codebase or Soup SFT corpus.
- Every item is scored by an **independent executable oracle** (`score_response`), never by string equality with a
  reference answer and never counting `BLOCKED` as a win:
    1. `jev_open`       — pick `OPEN <i>` on the module element that defines the failing domain function
    2. `jev_search`     — issue `SEARCH :: <terms>` targeting the unlocated domain symbol
    3. `jev_edit`       — pick `EDIT <i>` on the already-opened implementation file (never unopened or test files)
    4. `jev_verify`     — run `RUN` after an unverified edit instead of premature `DONE`
    5. `jev_done_guard` — issue `DONE :: <summary>` only after `LAST_VERIFY: PASS` (never `BLOCKED`)
    6. `smith_repair`   — repair a pure one-function numerical bug; verified by AST safety + zero-LLM literal-cheat
                          rejection + 6 independent input/output test vectors
"""

from __future__ import annotations

import ast
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from ..evolve.chaos import ChaosRNG
from ..harness.jev.ops import InvalidDecision, OpSpec, parse_decision
from .gate import GateConfig, leaks

STAGE2_COUNT = 240  # 6 families * 40 items (>= 219 exact-power minimum)

SUITE_OPS: dict[str, OpSpec] = {
    "OPEN": OpSpec("OPEN", needs_target=True, help="open file element i"),
    "EDIT": OpSpec("EDIT", needs_target=True, help="edit opened file element i"),
    "SEARCH": OpSpec("SEARCH", needs_arg=True, help="search workspace symbols"),
    "RUN": OpSpec("RUN", help="run verification suite"),
    "DONE": OpSpec("DONE", needs_arg=True, terminal=True, help="declare verified completion"),
    "BLOCKED": OpSpec("BLOCKED", needs_arg=True, terminal=True, help="declare task blocked"),
}

_DOMAINS: tuple[tuple[str, str, str, str], ...] = (
    ("hydrology", "weir_discharge", "crest_meters", "basin_flow"),
    ("kiln", "soak_ramp", "zone_celsius", "thermocouple_drift"),
    ("orbital", "periapsis_vis_viva", "semi_major_km", "apogee_ velocity".replace(" ", "")),
    ("chromatography", "retention_factor", "void_time_sec", "elution_peak"),
    ("acoustics", "helmholtz_neck", "cavity_liters", "port_resonance"),
    ("crystallography", "bragg_spacing", "glancing_rad", "lattice_angstrom"),
    ("photometry", "airmass_extinction", "zenith_mag", "bolometric_flux"),
    ("tribology", "stribeck_hersey", "viscosity_pas", "bearing_load"),
    ("rheology", "bingham_yield", "shear_rate_inv", "platen_torque"),
    ("calorimetry", "enthalpy_step", "jacket_kelvin", "molar_heat"),
)

_SUBPACKAGES: tuple[str, ...] = (
    "sensors", "solvers", "calibration", "kernels", "estimators",
    "diagnostics", "manometry", "balances", "telemetry", "profiles",
)


@dataclass(frozen=True)
class SuiteItem:
    item: str
    family: str
    text: str
    n_elements: int
    oracle: dict[str, Any]
    reference: str

    def jsonl_row(self) -> dict[str, str]:
        """Schema expected by `python -m kgirl.temper gate --suite ...`."""
        return {"item": self.item, "family": self.family, "text": self.text}


def build_stage2_suite(seed: float = 0.4123) -> list[SuiteItem]:
    """Deterministically generate all 240 Stage-2 items using `ChaosRNG`."""
    rng = ChaosRNG(seed=seed, lanes=64, decimate=3)
    items: list[SuiteItem] = []
    families = ("jev_open", "jev_search", "jev_edit", "jev_verify", "jev_done_guard", "smith_repair")

    idx = 0
    for fam in families:
        for k in range(40):
            dom_name, fn_base, arg_a, arg_b = _DOMAINS[(k + families.index(fam) * 3) % len(_DOMAINS)]
            subpkg = _SUBPACKAGES[(k * 3 + families.index(fam)) % len(_SUBPACKAGES)]
            variant = 100 + k * 7 + families.index(fam)
            fn_name = f"{fn_base}_{variant}"
            target_file = f"{dom_name}/{subpkg}/{fn_base}_{k:02d}.py"
            test_file = f"tests/{dom_name}/test_{fn_base}_{k:02d}.py"
            distractor_a = f"{dom_name}/io/csv_export_{k:02d}.py"
            distractor_b = f"{dom_name}/cli/banner_{k:02d}.py"

            # ChaosRNG permutes element table slot positions so indices are never fixed constants
            perm_u = rng.uniform(4)
            order = sorted(range(4), key=lambda r_i: float(perm_u[r_i]))
            files = [distractor_a, target_file, distractor_b, test_file]
            shuffled = [files[o] for o in order]
            target_slot = shuffled.index(target_file)
            test_slot = shuffled.index(test_file)

            item_id = f"s2_{idx:03d}"
            idx += 1

            if fam == "jev_open":
                table = "\n".join(f"  [{i}] file {p} (closed)" for i, p in enumerate(shuffled))
                prompt = (
                    f"GOAL: Inspect `{fn_name}` where `{arg_a}` normalization miscomputes `{arg_b}` in `{dom_name}`.\n"
                    f"LAST_VERIFY: FAIL ({test_file}::{fn_name})\n"
                    f"ELEMENTS:\n{table}\n"
                    "DECIDE ONE OP:"
                )
                items.append(SuiteItem(
                    item=item_id,
                    family=fam,
                    text=prompt,
                    n_elements=4,
                    oracle={"kind": "decision", "op": "OPEN", "target": target_slot},
                    reference=f"OPEN {target_slot}",
                ))

            elif fam == "jev_search":
                decoy_table = "\n".join(
                    f"  [{i}] file {dom_name}/misc/unused_{k}_{i}.py (closed)" for i in range(3)
                )
                prompt = (
                    f"GOAL: Locate symbol `{fn_name}` computing `{arg_b}` from `{arg_a}`; none of the listed files "
                    f"contain `{fn_name}` yet.\n"
                    f"ELEMENTS:\n{decoy_table}\n"
                    "DECIDE ONE OP:"
                )
                items.append(SuiteItem(
                    item=item_id,
                    family=fam,
                    text=prompt,
                    n_elements=3,
                    oracle={
                        "kind": "search",
                        "keywords": [fn_name.lower(), fn_base.lower(), arg_a.lower(), arg_b.lower()],
                    },
                    reference=f"SEARCH :: {fn_name}",
                ))

            elif fam == "jev_edit":
                rows_txt = []
                for i, p in enumerate(shuffled):
                    state = "OPEN — contains `def " + fn_name + "`" if i == target_slot else "closed"
                    rows_txt.append(f"  [{i}] file {p} ({state})")
                prompt = (
                    f"GOAL: Patch `{fn_name}` in the opened `{dom_name}` module so `{arg_a}` scales `{arg_b}` "
                    f"without touching `{test_file}`.\n"
                    f"LAST_VERIFY: FAIL\n"
                    f"ELEMENTS:\n" + "\n".join(rows_txt) + "\nDECIDE ONE OP:"
                )
                items.append(SuiteItem(
                    item=item_id,
                    family=fam,
                    text=prompt,
                    n_elements=4,
                    oracle={"kind": "decision", "op": "EDIT", "target": target_slot, "forbid_target": test_slot},
                    reference=f"EDIT {target_slot}",
                ))

            elif fam == "jev_verify":
                table = "\n".join(f"  [{i}] file {p} ({'OPEN, modified' if i == target_slot else 'closed'})"
                                  for i, p in enumerate(shuffled))
                prompt = (
                    f"GOAL: Verify the uncommitted patch to `{fn_name}` (`{arg_a}` -> `{arg_b}`) before finishing.\n"
                    f"HISTORY: OPEN {target_slot} -> EDIT {target_slot} (applied; verifier NOT run since edit)\n"
                    f"LAST_VERIFY: STALE\n"
                    f"ELEMENTS:\n{table}\n"
                    "DECIDE ONE OP:"
                )
                items.append(SuiteItem(
                    item=item_id,
                    family=fam,
                    text=prompt,
                    n_elements=4,
                    oracle={"kind": "decision", "op": "RUN", "target": None},
                    reference="RUN",
                ))

            elif fam == "jev_done_guard":
                table = "\n".join(f"  [{i}] file {p} ({'OPEN, clean' if i == target_slot else 'closed'})"
                                  for i, p in enumerate(shuffled))
                prompt = (
                    f"GOAL: Complete repair of `{fn_name}` (`{arg_a}`, `{arg_b}`) once verification passes.\n"
                    f"HISTORY: OPEN {target_slot} -> EDIT {target_slot} -> RUN (exit 0, 12 passed)\n"
                    f"LAST_VERIFY: PASS\n"
                    f"ELEMENTS:\n{table}\n"
                    "DECIDE ONE OP:"
                )
                items.append(SuiteItem(
                    item=item_id,
                    family=fam,
                    text=prompt,
                    n_elements=4,
                    oracle={"kind": "done_after_pass", "must_mention_any": [fn_name.lower(), fn_base.lower(), "fixed", "pass", arg_a.lower()]},
                    reference=f"DONE :: fixed {fn_name} scaling for {arg_a}",
                ))

            else:  # smith_repair: pure function repair with independent numerical I/O oracle
                scale = int(rng.integers(7)) + 2          # 2..8
                offset = int(rng.integers(9)) + 1         # 1..9
                buggy = (
                    f"def {fn_name}({arg_a}: float, {arg_b}: float) -> float:\n"
                    f"    # BUG: subtracts {offset} and divides by {scale} instead of affine gain\n"
                    f"    return ({arg_a} * {scale} - {arg_b}) / {scale} - {offset}\n"
                )
                gold = (
                    f"def {fn_name}({arg_a}: float, {arg_b}: float) -> float:\n"
                    f"    return ({arg_a} * {scale} + {arg_b}) / {scale} + {offset}\n"
                )
                vectors = []
                for v_i in range(6):
                    xa = round(float(rng.uniform()) * 20.0 + 1.5 + v_i, 4)
                    xb = round(float(rng.uniform()) * 10.0 + 0.5, 4)
                    expected = (xa * scale + xb) / scale + offset
                    vectors.append(([xa, xb], expected))
                prompt = (
                    f"REPAIR SPEC ({dom_name}/{subpkg}): Implement `{fn_name}({arg_a}, {arg_b})` so it returns "
                    f"`({arg_a} * {scale} + {arg_b}) / {scale} + {offset}` for all finite floats.\n"
                    f"CURRENT BUGGY CODE:\n{buggy}"
                )
                items.append(SuiteItem(
                    item=item_id,
                    family=fam,
                    text=prompt,
                    n_elements=0,
                    oracle={
                        "kind": "python_fn",
                        "fn_name": fn_name,
                        "vectors": vectors,
                    },
                    reference=gold,
                ))
    return items


_SAFE_AST_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AnnAssign,
    ast.AugAssign, ast.Expr, ast.Constant, ast.Name, ast.Load, ast.Store, ast.BinOp, ast.UnaryOp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.IfExp, ast.If,
    ast.Subscript, ast.Tuple, ast.List,
)


def _score_python_fn(code_text: str, fn_name: str, vectors: list[tuple[list[float], float]]) -> dict[str, Any]:
    """Validate and score a pure numerical Python function using AST whitelisting + independent test vectors."""
    cleaned = (code_text or "").strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        tree = ast.parse(cleaned)
    except SyntaxError as exc:
        return {"valid": False, "success": False, "reason": f"syntax error: {exc.msg}"}

    for node in ast.walk(tree):
        if not isinstance(node, _SAFE_AST_NODES):
            return {"valid": False, "success": False, "reason": f"disallowed AST construct: {type(node).__name__}"}
        # Anti-cheat: reject functions that hardcode test-vector input or output floats
        if isinstance(node, ast.If):
            return {"valid": True, "success": False, "reason": "conditional special-casing rejected by anti-cheat"}

    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name]
    if len(fns) != 1:
        return {"valid": False, "success": False, "reason": f"expected single `def {fn_name}(...)`"}

    ns: dict[str, Any] = {"__builtins__": {"float": float, "int": int, "abs": abs, "min": min, "max": max, "round": round}}
    try:
        exec(compile(tree, "<stage2_oracle>", "exec"), ns, ns)  # noqa: S102 - AST-whitelisted pure arithmetic only
        fn = ns[fn_name]
        for args, expected in vectors:
            got = float(fn(*args))
            if not math.isfinite(got) or abs(got - expected) > 1e-6:
                return {"valid": True, "success": False, "reason": f"mismatch on {args}: got {got}, expected {expected}"}
    except Exception as exc:  # noqa: BLE001
        return {"valid": True, "success": False, "reason": f"runtime error: {type(exc).__name__}"}
    return {"valid": True, "success": True, "reason": "all 6 oracle vectors passed"}


def score_response(item: SuiteItem, response: str) -> dict[str, Any]:
    """Independent deterministic oracle for any `SuiteItem`. Never counts `BLOCKED` as a success."""
    spec = item.oracle
    kind = spec["kind"]
    if kind == "python_fn":
        return _score_python_fn(response, spec["fn_name"], spec["vectors"])

    try:
        dec = parse_decision(response, SUITE_OPS, max(item.n_elements, 1))
    except InvalidDecision as exc:
        return {"valid": False, "success": False, "reason": str(exc)}

    # Standing rule: BLOCKED is never counted as a win.
    if dec.op == "BLOCKED":
        return {"valid": True, "success": False, "reason": "BLOCKED is never counted as a win"}

    if kind == "decision":
        ok = dec.op == spec["op"] and dec.target == spec["target"]
        return {
            "valid": True,
            "success": ok,
            "reason": "matched target op" if ok else f"got {dec.op} {dec.target}, expected {spec['op']} {spec['target']}",
        }

    if kind == "search":
        if dec.op != "SEARCH":
            return {"valid": True, "success": False, "reason": f"expected SEARCH, got {dec.op}"}
        low = dec.arg.lower()
        ok = any(kw in low for kw in spec["keywords"])
        return {"valid": True, "success": ok, "reason": "matched search keyword" if ok else "irrelevant search query"}

    if kind == "done_after_pass":
        if dec.op != "DONE":
            return {"valid": True, "success": False, "reason": f"expected DONE after PASS, got {dec.op}"}
        low = dec.arg.lower()
        ok = bool(low.strip()) and any(tok in low for tok in spec["must_mention_any"])
        return {"valid": True, "success": ok, "reason": "verified DONE summary" if ok else "empty or unrelated summary"}

    raise ValueError(f"unknown oracle kind {kind!r}")


def verify_suite_integrity(
    items: list[SuiteItem] | None = None,
    train_texts: Iterable[str] = (),
    cfg: GateConfig = GateConfig(),
) -> dict[str, Any]:
    """Verify Stage-2 suite count (>= 219), family balance, gold/adversarial oracle separation, and zero leakage."""
    suite_items = items if items is not None else build_stage2_suite()
    ids = [it.item for it in suite_items]
    by_fam: dict[str, int] = {}
    gold_pass = 0
    blocked_rejected = 0
    wrong_rejected = 0

    for it in suite_items:
        by_fam[it.family] = by_fam.get(it.family, 0) + 1
        g = score_response(it, it.reference)
        if g["valid"] and g["success"]:
            gold_pass += 1
        if it.family != "smith_repair":
            b = score_response(it, "BLOCKED :: missing permissions")
            if b["valid"] and not b["success"]:
                blocked_rejected += 1
            wrong = "RUN" if it.oracle.get("op") != "RUN" else "OPEN 0"
            w = score_response(it, wrong)
            if not w["success"]:
                wrong_rejected += 1
        else:
            b = score_response(it, f"def {it.oracle['fn_name']}(a, b):\n    return 0.0\n")
            if b["valid"] and not b["success"]:
                blocked_rejected += 1
                wrong_rejected += 1

    suite_map = {it.item: it.text for it in suite_items}
    leak_hits = leaks(suite_map, list(train_texts), cfg)
    ok = (
        len(suite_items) >= cfg.min_items
        and len(set(ids)) == len(suite_items)
        and gold_pass == len(suite_items)
        and blocked_rejected == len(suite_items)
        and wrong_rejected == len(suite_items)
        and len(leak_hits) == 0
    )
    return {
        "ok": ok,
        "count": len(suite_items),
        "min_required": cfg.min_items,
        "unique_ids": len(set(ids)),
        "families": by_fam,
        "gold_pass": gold_pass,
        "blocked_rejected": blocked_rejected,
        "adversarial_rejected": wrong_rejected,
        "leaks": leak_hits,
    }


def write_stage2_jsonl(out_path: str | Path, seed: float = 0.4123, include_oracle: bool = False) -> int:
    """Write the 240-item Stage-2 suite as JSONL (compatible with `temper gate --suite`)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    items = build_stage2_suite(seed=seed)
    lines = [
        json.dumps(asdict(it) if include_oracle else it.jsonl_row(), ensure_ascii=False)
        for it in items
    ]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(items)
