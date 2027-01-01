"""Evolve <-> Soup: what a quality-diversity run found can be remembered, and remembered runs can seed the next one.

    archive_to_soup(archive, pool)   each elite of a MAP-Elites archive becomes a *staged* fragment: its genome (the
                                     unit-cube vector), fitness, behavior cell and info ride in `data`. Staged means a
                                     person reviews it before it is ever recalled, exactly like `soup_remember`.
    seeds_from_soup(pool, n)         up to n genomes of the *active* (promoted) evolve fragments, as dicts a search
                                     can start from. Better-credited fragments are likelier to be drawn.

Nothing here runs a search. A fragment is identified by a digest of its genome, so storing the same archive twice adds
nothing (no reinforcement, and a fragment a person retired stays retired). The one draw in this module comes from
`kgirl.evolve.chaos.ChaosRNG` with a fixed seed: the same pool gives the same seeds.
"""

from __future__ import annotations

import json
from typing import Any, Iterable

import numpy as np

from ...evolve.chaos import ChaosRNG
from ..util import sha1
from .pool import Soup

SOURCE = "evolve_link"       # the curator never auto-promotes this source: a person does
TAG = "evolve"
SEED = 0.4123
INFO_KEYS = 8                # at most this many scalar `info` entries are kept with an elite


def _elites(archive: Any) -> list:
    """Elites from a MapElites (`.elites()`), its archive dict (cell -> Elite), or any iterable of elites."""
    if hasattr(archive, "elites"):
        return list(archive.elites())
    if isinstance(archive, dict):
        return list(archive.values())
    return list(archive)


def _scalar_info(info: dict | None) -> dict:
    out = {}
    for k, v in (info or {}).items():
        if isinstance(v, (bool, int, float, str)) and len(out) < INFO_KEYS:
            out[str(k)] = v if not isinstance(v, str) else v[:80]
    return out


def _digest(x: np.ndarray) -> str:
    return sha1(np.round(np.asarray(x, dtype=np.float64), 6).tobytes())[:16]


def archive_to_soup(archive, pool: Soup, *, kind: str = "skill", min_fitness: float | None = None) -> list[int]:
    """Store the archive's elites as staged fragments of `kind`; returns their fragment ids, best fitness first
    (those already stored are returned too, untouched). Elites below `min_fitness`, or with a non-finite fitness,
    are skipped."""
    ids: list[int] = []
    for e in sorted(_elites(archive), key=lambda e: (-float(e.fitness), tuple(e.cell))):
        fit = float(e.fitness)
        if not np.isfinite(fit) or (min_fitness is not None and fit < min_fitness):
            continue
        x = np.asarray(e.x, dtype=np.float64)
        tag = f"{TAG}:{_digest(x)}"
        row = pool.db.execute("SELECT id FROM fragments WHERE source=? AND tags=?", (SOURCE, tag)).fetchone()
        if row:
            ids.append(row["id"])
            continue
        cell = tuple(int(c) for c in e.cell)
        behavior = [round(float(b), 4) for b in e.behavior]
        data = json.dumps({"x": [round(float(v), 6) for v in x], "fitness": round(fit, 6), "behavior": behavior,
                           "cell": list(cell), "generation": int(getattr(e, "generation", 0)),
                           "info": _scalar_info(getattr(e, "info", None))}, sort_keys=True)
        text = (f"evolved candidate in behavior cell {cell} with fitness {fit:.4f}, behavior {behavior}, "
                f"{len(x)}-dimensional genome {tag}")
        ids.append(pool.add(text, kind=kind, tags=tag, source=SOURCE, status="staged", data=data))
    return ids


def seeds_from_soup(pool: Soup, n: int) -> list[dict]:
    """Up to `n` starting genomes from active evolve fragments: {"id", "x", "fitness", "behavior", "cell", "info",
    "utility"}. When more than n are active, they are drawn without replacement, weighted by utility, with a
    ChaosRNG at a fixed seed (so the draw repeats for the same pool). Fragments whose data cannot be read are
    ignored."""
    cands: list[tuple[Any, dict]] = []
    for f in pool.all(status="active"):
        if f.source != SOURCE:
            continue
        try:
            d = json.loads(f.data or "{}")
            x = [float(v) for v in d["x"]]
        except (ValueError, KeyError, TypeError):
            continue
        cands.append((f, {"id": f.id, "x": x, "fitness": d.get("fitness"), "behavior": d.get("behavior", []),
                          "cell": d.get("cell", []), "info": d.get("info", {}), "utility": f.utility}))
    n = max(0, int(n))
    if n == 0 or not cands:
        return []
    if len(cands) <= n:
        return [s for _, s in sorted(cands, key=lambda c: (-c[1]["utility"], c[0].id))]
    cands.sort(key=lambda c: c[0].id)
    u = np.maximum(np.asarray(ChaosRNG(SEED).uniform(len(cands))), 1e-12)
    w = np.array([c[1]["utility"] for c in cands])
    keys = u ** (1.0 / np.maximum(w, 1e-12))          # Efraimidis-Spirakis: the n largest keys, weighted by utility
    order = sorted(range(len(cands)), key=lambda i: (-keys[i], cands[i][0].id))[:n]
    return [cands[i][1] for i in order]
