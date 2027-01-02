"""Baseline-anchored G0-G4 gate certification for SEQUENCE-MoE (eos_moe).

Gates (fail-closed — any REJECT blocks promotion):
  - G0: Schema validity, exact dyadic Fraction entropy, evidence labels (L1/L2/L3),
        mirror sentence & im_start=151644 seeded terminal, CRT roundtrip, Feigenbaum ratios,
        ConcentrationGuard check.
  - G1: Held-out synthetic router/retrieval accuracy delta vs baseline across shadow_n >= 6 folds.
  - G2: Byte-identical deterministic replay (corpus, 256-expansion, manifests, trained router).
  - G3: Seal integrity, tamper rejection, MatrixDB hash-chain verification, atomic pointer swap
        promote + rollback, and byte-identical base weights before/after.
  - G4: No regression on existing kgirl test leaves (executed with the project venv Python).
"""
from __future__ import annotations

import copy
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from kgirl.evolve.chaos import ChaosRNG

from .constants import IM_END, IM_START, MIRROR_SENTENCE, verify_canonical_constants
from .corpus import (
    LENSES,
    build_canonical_corpus,
    build_expanded_corpus,
    write_corpus_artifacts,
)
from .math_core import (
    ConcentrationGuard,
    CRTPrimeAddress,
    EntropyGovernor,
    FeigenbaumAnnealer,
    build_manifest,
    canon_bytes,
    dyadic_entropy_bits,
    parse_dyadic_probs,
    seal_record,
    verify_manifest,
)
from .prime_store import PrimeMatrixStore
from .router import RetrievalMoERouter, make_heldout_synthetic_folds


def _validate_records(records: Sequence[dict[str, Any]], label: str) -> list[str]:
    errors: list[str] = []
    crt = CRTPrimeAddress()
    required = {
        "record_id", "lane", "direction", "rung", "dim", "space", "lens",
        "fact", "fact_evidence", "estimate", "estimate_evidence",
        "prompt", "next_token", "next_token_evidence",
        "entropy_bits", "entropy_exact", "dyadic_verified", "state",
        "crt_address", "crt_residues",
    }
    for idx, rec in enumerate(records):
        missing = required - set(rec.keys())
        if missing:
            errors.append(f"{label}[{idx}] missing keys: {sorted(missing)}")
            continue
        if rec["fact_evidence"] != "L1":
            errors.append(f"{label}[{idx}] fact_evidence != L1")
        if rec["estimate_evidence"] != "L2":
            errors.append(f"{label}[{idx}] estimate_evidence != L2")
        if rec["next_token_evidence"] != "L3":
            errors.append(f"{label}[{idx}] next_token_evidence != L3")
        if rec["lens"] not in LENSES:
            errors.append(f"{label}[{idx}] invalid lens {rec['lens']!r}")
        probs = [item["prob_fraction"] for item in rec["next_token"]]
        try:
            fracs = parse_dyadic_probs(probs)
            recomputed_h = dyadic_entropy_bits(fracs)
        except Exception as exc:
            errors.append(f"{label}[{idx}] dyadic parse error: {exc}")
            continue
        if abs(recomputed_h - float(rec["entropy_bits"])) > 1e-12:
            errors.append(f"{label}[{idx}] entropy mismatch: {recomputed_h} vs {rec['entropy_bits']}")
        addr = int(rec["crt_address"])
        residues = tuple(int(x) for x in rec["crt_residues"])
        if crt.encode(addr) != residues or crt.decode(residues) != addr:
            errors.append(f"{label}[{idx}] CRT roundtrip failed for {addr}")
    return errors


def gate_g0_schema(expand_count: int = 256, seed: float = 0.4123) -> dict[str, Any]:
    """G0: schema validity, constants, exact dyadic math, mirror terminal, CRT, Feigenbaum, guard."""
    consts = verify_canonical_constants()
    canonical = build_canonical_corpus()
    expanded = build_expanded_corpus(target_count=expand_count, seed=seed)

    errors: list[str] = []
    if len(canonical) != 24:
        errors.append(f"expected 24 canonical records, got {len(canonical)}")
    if len(expanded) != expand_count:
        errors.append(f"expected {expand_count} expanded records, got {len(expanded)}")
    errors.extend(_validate_records(canonical, "canonical"))
    errors.extend(_validate_records(expanded, "expanded"))

    # Terminal checks: source ends at im_end (complete), mirror ends at im_start (seeded)
    src_last = canonical[11]
    mir_last = canonical[23]
    if not (src_last["state"] == "complete" and src_last["entropy_bits"] == 0.0
            and src_last["next_token"][0]["token_id"] == IM_END):
        errors.append("source ladder terminal record failed complete/im_end invariant")
    if not (mir_last["state"] == "seeded" and mir_last["entropy_bits"] == 0.0
            and mir_last["next_token"][0]["token_id"] == IM_START
            and mir_last.get("mirror_sentence") == MIRROR_SENTENCE):
        errors.append("mirror ladder terminal record failed seeded/im_start/sentence invariant")

    # Governor 4-class verification
    gov = EntropyGovernor.calibrate_from_corpus(expanded, label="g0")
    gov_checks = {
        "complete": gov.classify(["1/1"], IM_END) == "complete",
        "frozen": gov.classify(["1/1"], 42) == "frozen",
        "alive": gov.classify(["1/2", "1/2"], 42) == "alive",
        "heat_death": gov.classify([1.0 / 152064] * 152064, 42) == "heat_death",
    }
    if not all(gov_checks.values()):
        errors.append(f"governor check failed: {gov_checks}")

    # Feigenbaum bifurcation ratio check
    feig = FeigenbaumAnnealer.verify_bifurcation_ratios()
    if not feig["converged"]:
        errors.append("Feigenbaum bifurcation ratios failed to converge")

    # ConcentrationGuard healthy vs collapsed embedding check
    guard = ConcentrationGuard(dim=64)
    rng = ChaosRNG(seed=0.4123)
    healthy_vecs = np.asarray(rng.normal((48, 64)), dtype=np.float64)
    collapsed_vecs = np.repeat(healthy_vecs[:1], 48, axis=0) + 1e-4 * healthy_vecs
    h_rep = guard.check_embeddings(healthy_vecs)
    c_rep = guard.check_embeddings(collapsed_vecs)
    if not h_rep["healthy"] or c_rep["healthy"]:
        errors.append(f"ConcentrationGuard failed: healthy={h_rep['flag']} collapsed={c_rep['flag']}")

    return {
        "gate": "G0",
        "name": "schema_and_invariants",
        "passed": len(errors) == 0,
        "canonical_count": len(canonical),
        "expanded_count": len(expanded),
        "constants": consts,
        "governor_checks": gov_checks,
        "feigenbaum_ratios": feig["ratios"],
        "concentration_guard": {"healthy": h_rep["flag"], "collapsed": c_rep["flag"]},
        "errors": errors,
    }


def gate_g1_router(expand_count: int = 256, shadow_n: int = 6, seed: float = 0.4123) -> dict[str, Any]:
    """G1: baseline-anchored Tier-A Retrieval-MoE accuracy on held-out synthetic folds."""
    if shadow_n < 6:
        raise ValueError(f"shadow_n must be >= 6, got {shadow_n}")
    records = build_expanded_corpus(target_count=expand_count, seed=seed)
    folds = make_heldout_synthetic_folds(records, shadow_n=shadow_n, seed=seed + 0.137)

    fold_reports: list[dict[str, Any]] = []
    for fold in folds:
        router = RetrievalMoERouter(records, seed=seed)
        train_info = router.fit(train_indices=fold["train_indices"], steps=220, base_lr=0.40)

        base_hits = 0
        moe_hits = 0
        agreements: list[float] = []
        for q in fold["queries"]:
            r_base = router.route_features(q["feat"], top_k=3, use_baseline=True)
            r_moe = router.route_features(q["feat"], top_k=3, use_baseline=False)
            if r_base.selected_expert == q["true_lens"]:
                base_hits += 1
            if r_moe.selected_expert == q["true_lens"]:
                moe_hits += 1
            agreements.append(r_moe.gate_agreement)

        total_q = len(fold["queries"])
        base_acc = base_hits / float(total_q)
        moe_acc = moe_hits / float(total_q)
        fold_reports.append({
            "fold": fold["fold"],
            "n_queries": total_q,
            "baseline_accuracy": round(base_acc, 4),
            "moe_accuracy": round(moe_acc, 4),
            "delta": round(moe_acc - base_acc, 4),
            "mean_gate_agreement": round(float(np.mean(agreements)), 4),
            "train_accuracy": train_info["train_accuracy"],
        })

    mean_base = float(np.mean([f["baseline_accuracy"] for f in fold_reports]))
    mean_moe = float(np.mean([f["moe_accuracy"] for f in fold_reports]))
    min_delta = float(min(f["delta"] for f in fold_reports))
    passed = (shadow_n >= 6) and (min_delta > 0.0) and (mean_moe >= 0.75) and ((mean_moe - mean_base) >= 0.30)

    return {
        "gate": "G1",
        "name": "router_accuracy_vs_baseline",
        "passed": passed,
        "shadow_n": shadow_n,
        "mean_baseline_accuracy": round(mean_base, 4),
        "mean_moe_accuracy": round(mean_moe, 4),
        "mean_delta": round(mean_moe - mean_base, 4),
        "min_fold_delta": round(min_delta, 4),
        "folds": fold_reports,
    }


def gate_g2_replay(expand_count: int = 256, seed: float = 0.4123) -> dict[str, Any]:
    """G2: byte-identical deterministic replay across two fresh builds and router trainings."""
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        a1 = write_corpus_artifacts(d1, expand_count=expand_count, seed=seed)
        a2 = write_corpus_artifacts(d2, expand_count=expand_count, seed=seed)

        file_pairs = [
            ("corpus.jsonl", Path(a1["corpus_path"]).read_bytes(), Path(a2["corpus_path"]).read_bytes()),
            ("manifest.json", Path(a1["manifest_path"]).read_bytes(), Path(a2["manifest_path"]).read_bytes()),
            (
                f"corpus_{expand_count}.jsonl",
                Path(a1["expanded_corpus_path"]).read_bytes(),
                Path(a2["expanded_corpus_path"]).read_bytes(),
            ),
            (
                f"manifest_{expand_count}.json",
                Path(a1["expanded_manifest_path"]).read_bytes(),
                Path(a2["expanded_manifest_path"]).read_bytes(),
            ),
        ]
        byte_checks = {name: (b1 == b2) for name, b1, b2 in file_pairs}

    records = build_expanded_corpus(target_count=expand_count, seed=seed)
    r1 = RetrievalMoERouter(records, seed=seed)
    r2 = RetrievalMoERouter(records, seed=seed)
    info1 = r1.fit(steps=160)
    info2 = r2.fit(steps=160)
    weights_identical = (
        np.array_equal(r1.W_gate, r2.W_gate)
        and np.array_equal(r1.b_gate, r2.b_gate)
        and info1["weights_sha256"] == info2["weights_sha256"]
    )
    passed = all(byte_checks.values()) and weights_identical
    return {
        "gate": "G2",
        "name": "byte_identical_replay",
        "passed": passed,
        "byte_checks": byte_checks,
        "router_weights_identical": weights_identical,
        "router_weights_sha256": info1["weights_sha256"],
        "canonical_root_sha256": a1["canonical_root_sha256"],
        "expanded_root_sha256": a1["expanded_root_sha256"],
    }


def gate_g3_seals_and_store(expand_count: int = 256, seed: float = 0.4123) -> dict[str, Any]:
    """G3: seal integrity, tamper rejection, MatrixDB hash chain, promote/rollback, immutable base."""
    records = build_expanded_corpus(target_count=expand_count, seed=seed)
    manifest = build_manifest(records)
    clean_verify = verify_manifest(records, manifest)

    # Tamper detection test (1-field mutation MUST fail)
    tampered = copy.deepcopy(records)
    tampered[0]["prompt"] = tampered[0]["prompt"] + " [tampered]"
    tamper_verify = verify_manifest(tampered, manifest)
    tamper_rejected = not tamper_verify["ok"]

    # PrimeMatrixStore: base immutability, fail-closed promote on REJECT, promote on ACCEPT, rollback
    rng = ChaosRNG(seed=seed)
    base_weights = {"lm_head_stub": np.asarray(rng.normal((16, 16)), dtype=np.float64)}
    router = RetrievalMoERouter(records, seed=seed)
    router.fit(steps=80)

    with PrimeMatrixStore(":memory:") as store:
        base_reg = store.register_base_weights(base_weights)
        base_sha_before = base_reg["bundle_sha256"]

        cand1 = store.stage_candidate("tier-a-v1", router.parameters(), crt_address=151644)
        # Fail-closed check: REJECT must raise PermissionError
        reject_blocked = False
        try:
            store.promote("tier-a-v1", gate_verdict="REJECT")
        except PermissionError:
            reject_blocked = True

        # Promote v1, stage & promote v2, rollback to v1
        p1 = store.promote("tier-a-v1", gate_verdict="ACCEPT", gate_sha256=manifest["root_sha256"])
        router.fit(steps=20)
        cand2 = store.stage_candidate("tier-a-v2", router.parameters(), crt_address=151645)
        p2 = store.promote("tier-a-v2", gate_verdict="ACCEPT", gate_sha256=manifest["root_sha256"])
        rb = store.rollback()

        # Verify CRT lookup roundtrip
        addr, mat, _ = store.get_delta_row(cand1["crt_residues"], "tier-a-v1:W_gate")
        crt_lookup_ok = (addr == 151644) and mat.shape == router.W_gate.shape

        integrity = store.verify_integrity()
        base_sha_after = store.base_bundle_sha256()

    base_unchanged = (base_sha_before == base_sha_after) and integrity["base"]["ok"]
    passed = (
        clean_verify["ok"]
        and tamper_rejected
        and reject_blocked
        and p1["active_pointer"] == "tier-a-v1"
        and p2["active_pointer"] == "tier-a-v2"
        and rb["active_pointer"] == "tier-a-v1"
        and crt_lookup_ok
        and integrity["ok"]
        and base_unchanged
    )
    return {
        "gate": "G3",
        "name": "seal_integrity_and_prime_store",
        "passed": passed,
        "manifest_ok": clean_verify["ok"],
        "tamper_rejected": tamper_rejected,
        "fail_closed_reject_blocked": reject_blocked,
        "promote_v1": p1["active_pointer"],
        "promote_v2": p2["active_pointer"],
        "rollback_pointer": rb["active_pointer"],
        "crt_lookup_ok": crt_lookup_ok,
        "matrixdb_ledger_ok": integrity["ledger"]["ok"],
        "base_bundle_sha256": base_sha_after,
        "base_unchanged": base_unchanged,
        "cand2_leaf_sha256": cand2["leaf_sha256"],
    }


def gate_g4_regression(
    repo_root: str | Path | None = None,
    python_bin: str | None = None,
    leaves: Sequence[tuple[str, list[str]]] | None = None,
) -> dict[str, Any]:
    """G4: no regression on existing kgirl suites."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    py = python_bin or sys.executable
    default_leaves = [
        ("tests.vessel.test_matrixdb", ["-m", "unittest", "tests.vessel.test_matrixdb"]),
        ("tests.evolve.test_evolve", ["-m", "unittest", "tests.evolve.test_evolve"]),
        ("tests/guild", ["-m", "unittest", "discover", "-s", "tests/guild", "-t", "."]),
    ]
    target_leaves = list(leaves) if leaves is not None else default_leaves
    env = {"PYTHONPATH": str(root / "src"), "PATH": "/usr/local/bin:/usr/bin:/bin"}

    results: list[dict[str, Any]] = []
    all_ok = True
    for name, args in target_leaves:
        proc = subprocess.run(
            [py, *args],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        ok = proc.returncode == 0
        if not ok:
            all_ok = False
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        results.append({
            "leaf": name,
            "cmd": " ".join([py, *args]),
            "exit_code": proc.returncode,
            "passed": ok,
            "tail": tail,
        })

    return {
        "gate": "G4",
        "name": "existing_kgirl_regression",
        "passed": all_ok,
        "leaves": results,
    }


def run_gates(
    *,
    expand_count: int = 256,
    shadow_n: int = 6,
    seed: float = 0.4123,
    run_regression: bool = True,
    repo_root: str | Path | None = None,
    python_bin: str | None = None,
) -> dict[str, Any]:
    """Execute G0-G4 fail-closed gate suite and seal the report."""
    g0 = gate_g0_schema(expand_count=expand_count, seed=seed)
    g1 = gate_g1_router(expand_count=expand_count, shadow_n=shadow_n, seed=seed)
    g2 = gate_g2_replay(expand_count=expand_count, seed=seed)
    g3 = gate_g3_seals_and_store(expand_count=expand_count, seed=seed)
    g4 = (
        gate_g4_regression(repo_root=repo_root, python_bin=python_bin)
        if run_regression
        else {"gate": "G4", "name": "existing_kgirl_regression", "passed": True, "skipped_by_caller": True, "leaves": []}
    )

    gates = {"G0": g0, "G1": g1, "G2": g2, "G3": g3, "G4": g4}
    all_passed = all(g["passed"] for g in gates.values())
    verdict = "ACCEPT" if all_passed else "REJECT"
    body = {
        "schema": "kgirl-eos-moe-gate-report-v1",
        "verdict": verdict,
        "shadow_n": shadow_n,
        "expand_count": expand_count,
        "seed": seed,
        "gates": gates,
    }
    seal = seal_record(body)
    body["report_sha256"] = seal["sha256"]
    body["report_n_bytes"] = seal["n_bytes"]
    return body
