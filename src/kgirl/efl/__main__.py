"""CLI entry point for `python -m kgirl.efl` and `kgirl efl`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

from . import closure, coherence, law, trajectories, verify, wake


def _load_matrix(spec: str) -> np.ndarray:
    """Load a 2D numeric matrix from a JSON string, .npy file, or whitespace/CSV text file."""
    s = spec.strip()
    if s.startswith("["):
        return np.asarray(json.loads(s), dtype=np.float64)
    p = Path(s)
    if not p.is_file():
        raise FileNotFoundError(f"matrix file not found: {spec}")
    if p.suffix == ".npy":
        return np.asarray(np.load(p, allow_pickle=False), dtype=np.float64)
    text = p.read_text(encoding="utf-8")
    delim = "," if "," in text.splitlines()[0] else None
    return np.loadtxt(p, delimiter=delim, dtype=np.float64)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="kgirl efl",
        description="Emergent Fractal Law (EFL v2.0): L0 verification, cross-scale closure, wake PDE, AI coherence, and research trajectory registry",
    )
    sub = ap.add_subparsers(dest="efl_cmd", required=True)

    p = sub.add_parser("verify", help="run all 12 recomputed L0 checks (E01-E12)")
    p.add_argument("--only", help="comma/space-separated check IDs (e.g. 'E01 E05 E12')")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("closure", help="run EFL v2.0 local 3-scale + 4-cell closure analysis on scale layers")
    p.add_argument("source", help="path to CSV/TSV/.npy (samples x scales) or JSON 2D array")
    p.add_argument("--surrogates", type=int, default=120)
    p.add_argument("--seed", type=float, default=0.4123)
    p.add_argument("--residuals", action="store_true", help="treat columns as residual increments (cumulative walk)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("coherence", help="score ensemble embeddings with repaired Kuramoto & spectral coherence")
    p.add_argument("source", help="path to CSV/.npy or JSON 2D array (M x d embeddings)")
    p.add_argument("--energy", type=float, default=0.0, help="boundary-energy proxy")
    p.add_argument("--tau", type=float, default=0.65, help="minimum coherence threshold")
    p.add_argument("--e-safe", type=float, default=0.30, help="maximum safe boundary energy")
    p.add_argument("--sign-blind", action="store_true", help="gate on spectral share instead of Kuramoto")

    p = sub.add_parser("wake", help="run a quick 1D EFL v2.0 massive centered-damping wake simulation")
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--gamma", type=float, default=0.4)
    p.add_argument("--gamma-m", type=float, default=1.5)
    p.add_argument("--v", type=float, default=1.0)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("dimension", help="compute exact similarity fractal dimension D = log(b)/log(lambda)")
    p.add_argument("--branching", "-b", type=int, required=True)
    p.add_argument("--scale", "-s", type=float, required=True)

    p = sub.add_parser("trajectories", help="query the consolidated kgirl research trajectory registry")
    p.add_argument("query", nargs="?", default="", help="optional search keywords")
    p.add_argument("--cluster", help="filter by cluster (theory_and_audits, bio_coherence, ml_engines, applied_science, agent_harness, governance)")
    p.add_argument("--evidence", help="filter by evidence token (e.g. L0, L1, L2, L3)")
    p.add_argument("--all", action="store_true", help="include cross-trajectory invariants and dead ends")
    p.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)

    if args.efl_cmd == "verify":
        only = [c.strip() for c in args.only.replace(",", " ").split() if c.strip()] if args.only else None
        res = verify.run_all(only=only)
        if args.json:
            print(json.dumps([r.__dict__ for r in res], indent=2))
        else:
            print(verify.render(res))
        return 0 if all(r.passed for r in res) else 1

    if args.efl_cmd == "closure":
        mat = _load_matrix(args.source)
        rep = (
            closure.analyze_residuals(mat, surrogates=args.surrogates, seed=args.seed)
            if args.residuals
            else closure.analyze_layers(mat, surrogates=args.surrogates, seed=args.seed)
        )
        print(json.dumps(rep.to_dict(), indent=2))
        return 0

    if args.efl_cmd == "coherence":
        mat = _load_matrix(args.source)
        out = coherence.coherence_gate(
            mat,
            boundary_energy=args.energy,
            tau_hi=args.tau,
            e_safe=args.e_safe,
            sign_aware=not args.sign_blind,
        )
        print(json.dumps(out, indent=2))
        return 0

    if args.efl_cmd == "wake":
        n, dx, dt = 32, 0.5, 0.1
        x = np.arange(n, dtype=np.float64) * dx
        w0 = np.sin(2.0 * np.pi * x / (n * dx))
        v0 = np.zeros_like(w0)
        res = wake.run_efl_wake(w0, v0, v=args.v, gamma=args.gamma, gamma_m=args.gamma_m, dx=dx, dt=dt, steps=args.steps)
        summary = {
            "stable": res.stable,
            "steps": args.steps,
            "cfl_dt_max": res.cfl_dt_max,
            "initial_energy": float(res.energy[0]),
            "final_energy": float(res.energy[-1]),
            "total_dissipated": float(res.dissipated[-1]),
            "max_balance_error": res.max_balance_error,
        }
        print(json.dumps(summary, indent=2))
        return 0 if res.stable else 1

    if args.efl_cmd == "dimension":
        d_val = law.fractal_dimension(args.branching, args.scale)
        print(json.dumps({"branching": args.branching, "scale": args.scale, "D_eff": d_val}, indent=2))
        return 0

    if args.efl_cmd == "trajectories":
        hits = trajectories.query_trajectories(args.query, cluster=args.cluster, evidence=args.evidence)
        if args.json:
            payload = {
                "trajectories": [h.to_dict() for h in hits],
                "invariants": list(trajectories.INVARIANTS) if args.all else [],
                "dead_ends": list(trajectories.DEAD_ENDS) if args.all else [],
            }
            print(json.dumps(payload, indent=2))
        else:
            print(trajectories.format_registry(hits, include_invariants=args.all))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
