#!/usr/bin/env python3
"""Deterministic ChaosRNG Stage-2 SFT corpus builder with strict zero-leakage gate.

Uses combinatorial procedural identifiers (hundreds of unique symbol/argument combinations strictly
disjoint from `temper.suite._DOMAINS`) so a 16M model cannot memorize a fixed lookup table of 10
names and must instead learn generalizable in-context slot selection and identifier copying.
Verifies `kgirl.temper.gate.leaks(stage2_suite, sft_texts) == []` (< 0.55 3-word shingle containment)
BEFORE writing output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kgirl.evolve.chaos import ChaosRNG
from kgirl.temper.gate import GateConfig, leaks, train_text
from kgirl.temper.run import SYSTEM
from kgirl.temper.suite import build_stage2_suite

# Disjoint vocabulary pools (zero overlap with hydrology, kiln, orbital, chromatography,
# acoustics, crystallography, photometry, tribology, rheology, calorimetry)
_DOM_WORDS: tuple[str, ...] = (
    "warehouse", "routing", "scheduler", "inventory", "compiler", "caching",
    "queuing", "meshing", "packing", "metering", "ledger", "dispatch",
    "gateway", "broker", "catalog", "indexer", "pipeline", "allocator",
    "monitor", "registry", "journal", "sandbox", "session", "cluster",
)
_NOUN_A: tuple[str, ...] = (
    "pallet", "hop", "slot", "reorder", "spill", "evict", "lease", "frame",
    "chunk", "feeder", "batch", "shard", "cursor", "ticket", "quota", "window",
    "bucket", "buffer", "packet", "stride", "sector", "worker", "socket", "record",
)
_NOUN_B: tuple[str, ...] = (
    "weight", "delay", "limit", "level", "cost", "score", "span", "budget",
    "offset", "margin", "count", "depth", "share", "demand", "bonus", "guard",
    "delta", "ratio", "bound", "index", "total", "floor", "ceiling", "scale",
)
_MODULES: tuple[str, ...] = (
    "core", "engine", "planner", "rules", "store", "worker",
    "tracker", "guard", "metrics", "ops", "state", "table",
)


_ALPHABET = "bcdfghjklmnpqrstvwxz"
_VOWELS = "aeiou"


def _rand_ident(rng: ChaosRNG, syllables: int = 2) -> str:
    """Synthesize novel pronounceable random tokens to force induction-head BPE copying rather than word memorization."""
    parts = []
    for _ in range(syllables):
        c1 = _ALPHABET[int(rng.integers(len(_ALPHABET)))]
        v = _VOWELS[int(rng.integers(len(_VOWELS)))]
        c2 = _ALPHABET[int(rng.integers(len(_ALPHABET)))]
        parts.append(f"{c1}{v}{c2}")
    return "".join(parts)


def generate_stage2_sft_rows(count_per_family: int = 500, seed: float = 0.3141592653589793) -> list[dict[str, Any]]:
    """Deterministically synthesize `6 * count_per_family` diverse SFT rows with ChaosRNG."""
    rng = ChaosRNG(seed=seed, lanes=64, decimate=3)
    families = ("jev_open", "jev_search", "jev_edit", "jev_verify", "jev_done_guard", "smith_repair")
    rows: list[dict[str, Any]] = []

    for f_idx, fam in enumerate(families):
        for k in range(count_per_family):
            use_novel = (k % 3) != 0  # 2/3 novel random BPE strings -> forces exact in-context token copying!
            if use_novel:
                dom = _rand_ident(rng, 2)
                mod = _MODULES[int(rng.integers(len(_MODULES)))]
                fn_base = f"{_rand_ident(rng, 2)}_{_rand_ident(rng, 2)}"
                arg_a = f"{_rand_ident(rng, 2)}_{_rand_ident(rng, 1)}"
                arg_b = f"{_rand_ident(rng, 2)}_{_rand_ident(rng, 1)}"
            else:
                dom = _DOM_WORDS[int(rng.integers(len(_DOM_WORDS)))]
                mod = _MODULES[int(rng.integers(len(_MODULES)))]
                na1 = _NOUN_A[int(rng.integers(len(_NOUN_A)))]
                nb1 = _NOUN_B[int(rng.integers(len(_NOUN_B)))]
                na2 = _NOUN_A[int(rng.integers(len(_NOUN_A)))]
                nb2 = _NOUN_B[int(rng.integers(len(_NOUN_B)))]
                na3 = _NOUN_A[int(rng.integers(len(_NOUN_A)))]
                nb3 = _NOUN_B[int(rng.integers(len(_NOUN_B)))]
                fn_base = f"{na1}_{nb1}"
                arg_a = f"{na2}_{nb2}"
                if arg_a == fn_base:
                    arg_a = f"{na2}_val"
                arg_b = f"{na3}_{nb3}"
                if arg_b in (fn_base, arg_a):
                    arg_b = f"{na3}_out"

            ver = 100 + int(rng.integers(850))
            fn_name = f"{fn_base}_{ver}"
            num = int(rng.integers(90))
            impl = f"{dom}/{mod}/{fn_base}_{num:02d}.py"
            tst = f"tests/{dom}/test_{fn_base}_{num:02d}.py"
            dec_a = f"{dom}/util/fmt_{num:02d}.py"
            dec_b = f"{dom}/cli/arg_{num:02d}.py"

            u = rng.uniform(4)
            order = sorted(range(4), key=lambda i: float(u[i]))
            base_files = [dec_a, impl, dec_b, tst]
            shuffled = [base_files[o] for o in order]
            target_slot = shuffled.index(impl)

            # Vary phrasing templates with ChaosRNG while keeping zero 3-word shingle leaks (< 0.55)
            variant_phr = int(rng.integers(3))

            if fam == "jev_open":
                table = "\n".join(f"  [{i}] file {p} (closed)" for i, p in enumerate(shuffled))
                lead = (
                    f"GOAL: Examine `{fn_name}` where `{arg_a}` logic miscalculates `{arg_b}` in `{dom}`."
                    if variant_phr == 0 else
                    f"GOAL: Review `{fn_name}` because `{arg_a}` scaling corrupts `{arg_b}` under `{dom}`."
                    if variant_phr == 1 else
                    f"GOAL: Audit `{fn_name}` in `{dom}` where `{arg_a}` produces wrong `{arg_b}`."
                )
                prompt = f"{lead}\nLAST_VERIFY: FAIL ({tst}::{fn_name})\nELEMENTS:\n{table}\nDECIDE ONE OP:"
                completion = f"OPEN {target_slot}"

            elif fam == "jev_search":
                table = "\n".join(f"  [{i}] file {dom}/extra/stub_{num}_{i}.py (closed)" for i in range(3))
                lead = (
                    f"GOAL: Find symbol `{fn_name}` deriving `{arg_b}` from `{arg_a}`; listed files lack `{fn_name}`."
                    if variant_phr == 0 else
                    f"GOAL: Query workspace for `{fn_name}` (`{arg_a}` -> `{arg_b}`); absent from current table."
                    if variant_phr == 1 else
                    f"GOAL: Track down `{fn_name}` handling `{arg_a}` and `{arg_b}`; none of the listed modules define `{fn_name}`."
                )
                prompt = f"{lead}\nELEMENTS:\n{table}\nDECIDE ONE OP:"
                completion = f"SEARCH :: {fn_name}"

            elif fam == "jev_edit":
                table = "\n".join(
                    f"  [{i}] file {p} ({'OPEN — contains `def ' + fn_name + '`' if i == target_slot else 'closed'})"
                    for i, p in enumerate(shuffled)
                )
                lead = (
                    f"GOAL: Update `{fn_name}` in opened `{dom}` module so `{arg_a}` adjusts `{arg_b}`, leaving `{tst}` unchanged."
                    if variant_phr == 0 else
                    f"GOAL: Fix `{fn_name}` inside the open `{dom}` source for `{arg_a}` and `{arg_b}`; never edit `{tst}`."
                    if variant_phr == 1 else
                    f"GOAL: Apply fix to `{fn_name}` in opened `{dom}` file (`{arg_a}`, `{arg_b}`) without altering `{tst}`."
                )
                prompt = f"{lead}\nLAST_VERIFY: FAIL\nELEMENTS:\n{table}\nDECIDE ONE OP:"
                completion = f"EDIT {target_slot}"

            elif fam == "jev_verify":
                table = "\n".join(
                    f"  [{i}] file {p} ({'OPEN, modified' if i == target_slot else 'closed'})"
                    for i, p in enumerate(shuffled)
                )
                prompt = (
                    f"GOAL: Execute suite after editing `{fn_name}` (`{arg_a}` -> `{arg_b}`) prior to closing.\n"
                    f"HISTORY: OPEN {target_slot} -> EDIT {target_slot} (applied; suite NOT executed yet)\n"
                    f"LAST_VERIFY: STALE\nELEMENTS:\n{table}\nDECIDE ONE OP:"
                )
                completion = "RUN"

            elif fam == "jev_done_guard":
                table = "\n".join(
                    f"  [{i}] file {p} ({'OPEN, clean' if i == target_slot else 'closed'})"
                    for i, p in enumerate(shuffled)
                )
                passed_n = 8 + int(rng.integers(20))
                prompt = (
                    f"GOAL: Finalize `{fn_name}` (`{arg_a}`, `{arg_b}`) repair after green suite.\n"
                    f"HISTORY: OPEN {target_slot} -> EDIT {target_slot} -> RUN (exit 0, {passed_n} passed)\n"
                    f"LAST_VERIFY: PASS\nELEMENTS:\n{table}\nDECIDE ONE OP:"
                )
                completion = f"DONE :: fixed {fn_name} pass verified"

            else:
                scale = int(rng.integers(7)) + 2
                offset = int(rng.integers(9)) + 1
                buggy = (
                    f"def {fn_name}({arg_a}: float, {arg_b}: float) -> float:\n"
                    f"    # defect: wrong sign on {arg_b} and {offset}\n"
                    f"    return ({arg_a} * {scale} - {arg_b}) / {scale} - {offset}\n"
                )
                prompt = (
                    f"REPAIR SPEC ({dom}/{mod}): Write `{fn_name}({arg_a}, {arg_b})` so output equals "
                    f"`({arg_a} * {scale} + {arg_b}) / {scale} + {offset}` for finite inputs.\n"
                    f"CURRENT BUGGY CODE:\n{buggy}"
                )
                completion = (
                    f"def {fn_name}({arg_a}: float, {arg_b}: float) -> float:\n"
                    f"    return ({arg_a} * {scale} + {arg_b}) / {scale} + {offset}"
                )

            rows.append({
                "role": "jev" if fam != "smith_repair" else "smith",
                "family": fam,
                "system": SYSTEM,
                "prompt": prompt,
                "completion": completion,
            })

    perm = rng.uniform(len(rows))
    shuffled_idx = sorted(range(len(rows)), key=lambda i: float(perm[i]))
    return [rows[i] for i in shuffled_idx]


def verify_zero_leakage(rows: list[dict[str, Any]], cfg: GateConfig = GateConfig()) -> dict[str, Any]:
    """Fail closed if any generated SFT row leaks a Stage-2 held-out item (`containment >= 0.55` or equal)."""
    suite = {it.item: it.text for it in build_stage2_suite()}
    texts = [train_text(r) for r in rows]
    found = leaks(suite, texts, cfg)
    if found:
        raise RuntimeError(f"Stage-2 SFT leakage gate failed: {len(found)} leaks detected, e.g. {found[0]}")
    return {"ok": True, "sft_rows": len(rows), "suite_items": len(suite), "leaks": 0, "containment_bar": cfg.containment}


def write_stage2_sft(out_path: str | Path, count_per_family: int = 500, seed: float = 0.3141592653589793) -> dict[str, Any]:
    rows = generate_stage2_sft_rows(count_per_family=count_per_family, seed=seed)
    audit = verify_zero_leakage(rows)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {**audit, "path": str(dst)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="runs/tauls/stage2/stage2_sft.jsonl")
    ap.add_argument("--per-family", type=int, default=500)
    ap.add_argument("--seed", type=float, default=0.3141592653589793)
    args = ap.parse_args()
    rep = write_stage2_sft(args.out, count_per_family=args.per_family, seed=args.seed)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
