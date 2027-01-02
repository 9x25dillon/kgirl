"""Seven drills. Gates are constants here, written before the drills were first run; change one only with a reason."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Callable

import numpy as np

from .loop import CampParams, participation, run
from .renewal import fit, life_rates, renew

SWAP = 3000
GATES = {
    "compress_margin": 0.30,  # learned coherence − frozen coherence
    "shock_drop": 0.30,  # coherence lost at the swap
    "shock_return": 0.95,  # share of pre-swap coherence regained
    "renewal_edge": 0.95,  # held-out MSE(renewal) must be below this × MSE(rival)
    "stack_r2": 0.90,  # renewal fit at every level
    "stack_collapse": 0.05,  # worst RMS gap between rescaled levels
    "nine_band": 1.0,  # effective dimension within 9 ± this at every size
}


@dataclass(frozen=True)
class Result:
    drill: str
    question: str
    passed: bool
    measured: dict

    def to_dict(self) -> dict:
        return asdict(self)


def _m(a) -> float:
    return round(float(np.nanmean(a)), 4)


def _paired(d: np.ndarray) -> dict:
    """Mean of paired differences and a normal 95 % interval."""
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    return {
        "mean": round(float(d.mean()), 4),
        "low": round(float(d.mean() - half), 4),
        "high": round(float(d.mean() + half), 4),
    }


def spark() -> Result:
    still = run(CampParams(motion=0.0), 20, 1000).final_norm
    moved = run(CampParams(), 20, 1000).final_norm
    return Result(
        "spark",
        "Does nothing stay nothing until something moves?",
        bool((still == 0).all() and (moved > 1e-3).all()),
        {
            "norm_from_zero": float(still.max()),
            "smallest_norm_from_motion": round(float(moved.min()), 4),
        },
    )


def compress() -> Result:
    on = run(CampParams(), 20, SWAP).R[-500:, :, 0].mean(0)
    off = run(CampParams(learn=False), 20, SWAP).R[-500:, :, 0].mean(0)
    return Result(
        "compress",
        "Does learning from the miss build coherence?",
        bool(on.mean() - off.mean() >= GATES["compress_margin"]),
        {"coherence_learning": _m(on), "coherence_frozen": _m(off)},
    )


def shock() -> Result:
    R = run(CampParams(), 20, 9000, SWAP).R[:, :, 0]
    pre, hit, late = (
        R[SWAP - 500 : SWAP].mean(),
        R[SWAP + 10 : SWAP + 60].mean(),
        R[-500:].mean(),
    )
    return Result(
        "shock",
        "Does coherence break when the world is swapped, then renew?",
        bool(pre - hit >= GATES["shock_drop"] and late >= GATES["shock_return"] * pre),
        {"before": _m(pre), "just_after": _m(hit), "end": _m(late)},
    )


def renewal() -> Result:
    """Rates are fitted on one set of worlds and scored on another."""
    curve = lambda s: (
        run(CampParams(), 20, 12000, SWAP, seed=s).R[SWAP + 10 :, :, 0].mean(1)
    )
    train, held = curve(0.4123), curve(0.7719)
    t = np.arange(len(held), dtype=float)
    fits = {k: fit(train, k) for k in ("renewal", "hyperbolic")}
    mse = {k: float(((f(t) - held) ** 2).mean()) for k, f in fits.items()}
    law = fits["renewal"]
    return Result(
        "renewal",
        "Does the renewal law predict unseen recoveries better than its rival?",
        bool(mse["renewal"] < GATES["renewal_edge"] * mse["hyperbolic"]),
        {
            "train_r2": {k: round(f.r2, 4) for k, f in fits.items()},
            "held_out_mse": {k: float(f"{v:.3g}") for k, v in mse.items()},
            "alpha": float(f"{law.alpha:.3g}"),
            "gamma": float(f"{law.gamma:.3g}"),
        },
    )


def stack() -> Result:
    """EFL's own claim: the same law at every level, with only the scale changed."""
    R = run(CampParams(n=256, depth=3), 12, 9000, SWAP).R[SWAP + 10 :].mean(1)
    fits = [fit(R[:, l]) for l in range(R.shape[1])]
    u = np.linspace(0, 4, 200)
    t = np.arange(len(R), dtype=float)
    shapes, reach = [], []
    for l, f in enumerate(fits):
        smooth = np.convolve(R[:, l], np.ones(25) / 25, "same")
        shapes.append((np.interp(u / f.rate, t, smooth) - f.end) / f.drop)
        reach.append(bool(4 / f.rate <= t[-1]))
    gaps = [
        float(np.sqrt(((shapes[i] - shapes[j]) ** 2).mean()))
        for i in range(3)
        for j in range(i)
    ]
    ok = (
        all(f.r2 >= GATES["stack_r2"] and f.drop < 0 for f in fits)
        and max(gaps) <= GATES["stack_collapse"]
    )
    return Result(
        "stack",
        "Does the same law appear at every level, with only the scale changed?",
        bool(ok and all(reach)),
        {
            "r2": [round(f.r2, 4) for f in fits],
            "rate": [float(f"{f.rate:.3g}") for f in fits],
            "start": [round(f.end + f.drop, 3) for f in fits],
            "end": [round(f.end, 3) for f in fits],
            "worst_gap": round(max(gaps), 4),
            "window_covers_four_time_constants": reach,
        },
    )


def mirror() -> Result:
    """A loop that forecasts its own miss, against (a) a twin with the same average learning rate and
    (b) the best constant rate, chosen on separate worlds. Score: mean miss after warm-up, swap included."""
    base = CampParams(noise=0.05)
    score = lambda tr: 1.0 - tr.R[1000:, :, 0].mean(0)
    grid = (0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32)
    tune = {
        e: float(score(run(replace(base, eta=e), 12, 6000, SWAP, seed=0.1931)).mean())
        for e in grid
    }
    best = min(tune, key=tune.get)
    selfm = run(replace(base, self_gain=20.0), 24, 6000, SWAP, seed=0.6417)
    mean_eta = float(selfm.eta[1000:].mean())
    twin = run(replace(base, eta=mean_eta), 24, 6000, SWAP, seed=0.6417)
    champ = run(replace(base, eta=best), 24, 6000, SWAP, seed=0.6417)
    vs_twin, vs_best = (
        _paired(score(twin) - score(selfm)),
        _paired(score(champ) - score(selfm)),
    )
    return Result(
        "mirror",
        "Does modelling itself help the loop, beyond simply learning faster?",
        bool(vs_twin["low"] > 0 and vs_best["low"] > 0),
        {
            "miss_self": _m(score(selfm)),
            "miss_twin": _m(score(twin)),
            "miss_best_constant": _m(score(champ)),
            "twin_rate": round(mean_eta, 4),
            "best_constant_rate": best,
            "gain_over_twin": vs_twin,
            "gain_over_best_constant": vs_best,
        },
    )


def nine() -> Result:
    dims = {}
    for n in (32, 64, 128, 256):
        x = run(CampParams(n=n), 8, 4000, keep_x=True).x[1000:]
        dims[n] = round(
            float(np.mean([participation(x[:, s]) for s in range(x.shape[1])])), 2
        )
    return Result(
        "nine",
        "Does the world settle near nine dimensions at every size?",
        all(abs(d - 9) <= GATES["nine_band"] for d in dims.values()),
        {"dimension_by_size": dims},
    )


def life_link(steps: int = 400) -> float:
    """Largest gap between kgirl.life's organization step and the renewal closed form (Level 0 check)."""
    from kgirl.life.chaos import ChaosStream
    from kgirl.life.core import LifeParams, Organism, step

    p, rng = LifeParams(), ChaosStream(0.77)
    s, worst = Organism(p, d=8).state, 0.0
    for _ in range(steps):
        nxt, rec = step(p, s, [0.5 * rng.normal() for _ in range(8)], 0.5)
        rates = life_rates(p.a, p.b, s.F, s.C, rec.dissipation, rec.err**2)
        worst, s = max(worst, abs(renew(s.O, *rates) - nxt.O)), nxt
    return worst


DRILLS: dict[str, Callable[[], Result]] = {
    f.__name__: f for f in (spark, compress, shock, renewal, stack, mirror, nine)
}


def disclose_result(result: Result, kernel, *, seed: float = 0.4123) -> dict:
    """Seal a camp measurement when an explicit Truth kernel is supplied."""
    threshold_map = {
        "compress": {"compress_margin": GATES["compress_margin"]},
        "shock": {
            "shock_drop": GATES["shock_drop"],
            "shock_return": GATES["shock_return"],
        },
        "renewal": {"renewal_edge": GATES["renewal_edge"]},
        "stack": {
            "stack_r2": GATES["stack_r2"],
            "stack_collapse": GATES["stack_collapse"],
        },
        "nine": {"nine_band": GATES["nine_band"]},
    }
    locked = threshold_map.get(result.drill, {})
    threshold_name, threshold = next(iter(locked.items()), (None, None))
    context = {
        "gate": result.drill,
        "question": result.question,
        "measured": result.measured,
        "gate_constants": GATES,
        "locked_thresholds": locked,
    }
    return kernel.emit(
        action_id=f"camp/{result.drill}",
        action="camp_drill",
        status="PASS" if result.passed else "FAIL",
        evidence_level="L1",
        measured={"passed": float(result.passed), **result.measured},
        threshold_name=threshold_name,
        threshold=threshold,
        thresholds=locked,
        seed=seed,
        context=context,
    )


def run_camp(names=None, truth_kernel=None, *, seed: float = 0.4123) -> list[Result]:
    results = [DRILLS[k]() for k in (names or DRILLS)]
    if truth_kernel is not None:
        for result in results:
            disclose_result(result, truth_kernel, seed=seed)
    return results
