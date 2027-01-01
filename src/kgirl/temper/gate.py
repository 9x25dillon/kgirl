"""The model-swap gate: may a fine-tuned model replace its base? Standard library only; deterministic.

Every input is a measurement the user can inspect; the verdict is ACCEPT only if every gate passes, REJECT if
any gate fails, and INCOMPLETE if a required measurement is missing (an INCOMPLETE swap never happens).

    G0  preconditions   ≥ min_items held-out items (219 by exact unconditional McNemar power); base and tuned paired on
                        identical (item, seed) runs; one served artifact (the GGUF Ollama will serve, by sha) behind
                        every tuned row; no training example contains a held-out item (3-word shingle containment ≥ 0.55,
                        or equal text). Evidence must be boolean (the string "false" is not a failure), runs
                        unique per (arm, item, seed, temperature), the served artifact sha pinned, and every
                        evaluated item present in the suite so the leak check cannot be vacuous
    G1  validity        the valid-decision rate is non-inferior: one-sided lower bound of Δ > −margin (0.02)
    G2  success         task success is superior: one-sided p < α (0.05). One run per item: exact McNemar on
                        the discordant pairs. Several seeds per item: exact sign test on per-item mean success
                        (the same exact binomial, never an asymptotic z), so seeds are repeated measures of an
                        item, not independent trials
    G3  families        no task family loses more than 0.05 success
    G4  shadow          on unscored real traffic, the share of parsed decisions that change stays ≤ 0.25

Evaluation must run at the temperatures the model is served at (Jev: 0.1, 0.5, 0.9), with chaos seeds, so the
gate sees the behaviour that will ship.

Planning: `required_items(δ)` computes the **exact unconditional McNemar sample size** matching G2's exact binomial
test (`connor_items(δ)` retains Connor 1987's normal approximation for reference, which under-sizes discrete binomial
tails). With 20 % of items discordant and α 0.05 one-sided at 80 % power:
  - δ = 0.160 requires **53** items (asymptotic Connor: 47, whose exact power is only 0.745)
  - δ = 0.078 requires **219** items (asymptotic Connor: 202 / ~200, whose exact power at 200 is 0.779)
  - δ = 0.050 requires **527** items (asymptotic Connor: 493, whose exact power is only 0.774)
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from statistics import NormalDist
from typing import Iterable

_Z = NormalDist()
_WORD = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class GateConfig:
    alpha: float = 0.05
    validity_margin: float = 0.02
    family_drop: float = 0.05
    shadow_budget: float = 0.25
    min_items: int = 219
    containment: float = 0.55
    shingle_k: int = 3


# ----------------------------------------------------------------------------------------------- planning & statistics

def binom_upper_tail(k: int, n: int) -> float:
    """P(X ≥ k) for X ~ Binomial(n, ½), computed in log space."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k, n + 1)]
    m = max(logs)
    return min(1.0, math.exp(m) * sum(math.exp(v - m) for v in logs))


@lru_cache(maxsize=4096)
def _critical_mcnemar_k(m: int, alpha: float) -> int:
    """Smallest integer k with 2*k > m and binom_upper_tail(k, m) < alpha (or m + 1 if impossible)."""
    if m <= 0:
        return 1
    lo, hi = m // 2 + 1, m + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if binom_upper_tail(mid, m) < alpha:
            hi = mid
        else:
            lo = mid + 1
    return lo


def connor_items(delta: float, discordance: float = 0.2, alpha: float = 0.05, power: float = 0.8) -> int:
    """Asymptotic normal-approximation paired sample size, Connor (1987). Under-sizes exact McNemar; kept for audit comparison."""
    if not 0 < discordance <= 1.0:
        raise ValueError("need 0 < discordance <= 1")
    if not 0 < delta < discordance:
        raise ValueError("need 0 < delta < discordance")
    za, zb = _Z.inv_cdf(1 - alpha), _Z.inv_cdf(power)
    return math.ceil(((za * math.sqrt(discordance) + zb * math.sqrt(discordance - delta ** 2)) / delta) ** 2)


def exact_mcnemar_power(n: int, delta: float, discordance: float = 0.2, alpha: float = 0.05) -> float:
    """Exact unconditional power of G2's one-sided exact McNemar test on `n` paired items.

    Under discordant rate `d = p01 + p10` and net gain `delta = p01 - p10` (`0 < delta <= d`), the number of
    discordant pairs `M = b + c ~ Binomial(n, d)` and `C | M=m ~ Binomial(m, q)` with `q = 1/2 + delta / (2*d)`.
    """
    if n <= 0 or delta <= 0:
        return 0.0
    if not 0 < discordance <= 1.0:
        raise ValueError("need 0 < discordance <= 1")
    if delta > discordance:
        raise ValueError("need delta <= discordance")
    q = min(1.0, max(0.0, 0.5 + delta / (2.0 * discordance)))
    lg = [math.lgamma(i + 1) for i in range(n + 1)]
    sd = math.sqrt(n * discordance * (1.0 - discordance))
    m_lo = max(1, int(n * discordance - 9.0 * sd))
    m_hi = min(n, int(n * discordance + 9.0 * sd) + 2)
    lgn = lg[n]
    total = 0.0
    for m in range(m_lo, m_hi + 1):
        k = _critical_mcnemar_k(m, alpha)
        if k > m:
            continue
        if discordance >= 1.0:
            pm = 1.0 if m == n else 0.0
        else:
            pm = math.exp(lgn - lg[m] - lg[n - m] + m * math.log(discordance) + (n - m) * math.log(1.0 - discordance))
        if pm < 1e-16:
            continue
        if q >= 1.0:
            tail = 1.0
        elif q <= 0.0:
            tail = 0.0
        else:
            lq, l1q = math.log(q), math.log(1.0 - q)
            logs = [lg[m] - lg[c] - lg[m - c] + c * lq + (m - c) * l1q for c in range(k, m + 1)]
            mx = max(logs)
            tail = min(1.0, math.exp(mx) * sum(math.exp(v - mx) for v in logs))
        total += pm * tail
    return min(1.0, total)


def required_items(
    delta: float,
    discordance: float = 0.2,
    alpha: float = 0.05,
    power: float = 0.8,
    *,
    exact: bool = True,
) -> int:
    """Paired items needed to detect a success gain `delta` at one-sided `alpha` and target `power`.

    Defaults to exact unconditional McNemar power (`exact=True`), returning the smallest `N` such that every `N' >= N`
    achieves at least `power` (guarding against discrete binomial sawtooth dips). Pass `exact=False` for Connor (1987).
    """
    if not 0 < discordance <= 1.0:
        raise ValueError("need 0 < discordance <= 1")
    if not 0 < delta < discordance:
        raise ValueError("need 0 < delta < discordance")
    c0 = connor_items(delta, discordance, alpha, power)
    if not exact:
        return c0
    n_lo = max(1, int(c0 * 0.85))
    n_hi = max(n_lo + 40, int(c0 * 1.35) + 45)
    while exact_mcnemar_power(n_hi, delta, discordance, alpha) < power:
        n_hi = int(n_hi * 1.5) + 40
    q = min(1.0, max(0.0, 0.5 + delta / (2.0 * discordance)))
    lg = [math.lgamma(i + 1) for i in range(n_hi + 1)]
    tails = [0.0] * (n_hi + 1)
    for m in range(1, n_hi + 1):
        k = _critical_mcnemar_k(m, alpha)
        if k > m:
            continue
        if q >= 1.0:
            tails[m] = 1.0
        elif q > 0.0:
            lq, l1q = math.log(q), math.log(1.0 - q)
            logs = [lg[m] - lg[c] - lg[m - c] + c * lq + (m - c) * l1q for c in range(k, m + 1)]
            mx = max(logs)
            tails[m] = min(1.0, math.exp(mx) * sum(math.exp(v - mx) for v in logs))

    last_below = n_lo - 1
    for n in range(n_lo, n_hi + 1):
        sd = math.sqrt(n * discordance * (1.0 - discordance))
        a = max(1, int(n * discordance - 9.0 * sd))
        b = min(n, int(n * discordance + 9.0 * sd) + 2)
        lgn = lg[n]
        pw = 0.0
        for m in range(a, b + 1):
            tm = tails[m]
            if tm <= 0.0:
                continue
            if discordance >= 1.0:
                pm = 1.0 if m == n else 0.0
            else:
                pm = math.exp(
                    lgn - lg[m] - lg[n - m] + m * math.log(discordance) + (n - m) * math.log(1.0 - discordance)
                )
            pw += pm * tm
        if pw < power:
            last_below = n
    return last_below + 1


def minimum_detectable(
    n: int,
    discordance: float = 0.2,
    alpha: float = 0.05,
    power: float = 0.8,
    *,
    exact: bool = True,
) -> float:
    """Smallest gain `n` paired items detect at one-sided `alpha` and target `power`."""
    if n < 2:
        raise ValueError("need n >= 2")
    if not 0 < discordance <= 1.0:
        raise ValueError("need 0 < discordance <= 1")
    lo, hi = 1e-6, discordance - 1e-9
    if not exact:
        for _ in range(80):
            mid = (lo + hi) / 2.0
            if connor_items(mid, discordance, alpha, power) > n:
                lo = mid
            else:
                hi = mid
        return hi
    if exact_mcnemar_power(n, hi, discordance, alpha) < power:
        return discordance
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if exact_mcnemar_power(n, mid, discordance, alpha) < power:
            lo = mid
        else:
            hi = mid
    # Ensure inversion consistency against integer rounding + assured envelope
    while hi < discordance - 1e-6 and required_items(hi, discordance, alpha, power, exact=True) > n:
        hi = min(discordance - 1e-9, hi * 1.002 + 1e-5)
    return hi


def paired_lower_bound(diffs: list[float], alpha: float) -> tuple[float, float]:
    """(mean, one-sided lower 1−α bound) of paired per-item differences (normal approximation)."""
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else 0.0
    return mean, mean - _Z.inv_cdf(1 - alpha) * math.sqrt(var / n)


# ----------------------------------------------------------------------------------------------- leakage

def _norm(text: str) -> str:
    return " ".join(w.lower() for w in _WORD.findall(text or ""))


def _shingles(text: str, k: int) -> set[str]:
    words = _norm(text).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def leaks(suite: dict[str, str], train: Iterable[str], cfg: GateConfig = GateConfig()) -> list[dict]:
    """Held-out items whose text appears in a training example: equal after normalization, or with at least
    `containment` of the item's shingles inside one example. An inverted index keeps this linear in the text."""
    index: dict[str, list[int]] = {}
    exact: dict[str, int] = {}
    for j, text in enumerate(train):
        exact.setdefault(_norm(text), j)
        for s in _shingles(text, cfg.shingle_k):
            index.setdefault(s, []).append(j)
    found = []
    for item, text in suite.items():
        if _norm(text) in exact:
            found.append({"item": item, "train_row": exact[_norm(text)], "containment": 1.0})
            continue
        sh = _shingles(text, cfg.shingle_k)
        if not sh:
            continue
        counts: dict[int, int] = {}
        for s in sh:
            for j in set(index.get(s, ())):
                counts[j] = counts.get(j, 0) + 1
        if counts:
            j, c = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))
            if c / len(sh) >= cfg.containment:
                found.append({"item": item, "train_row": j, "containment": round(c / len(sh), 3)})
    return found


def train_text(row: dict) -> str:
    """The text of one `soup export-sft` row, whatever its role."""
    return " ".join(str(row.get(k, "")) for k in ("instruction", "context", "output", "system", "prompt", "completion"))


# ----------------------------------------------------------------------------------------------- the gate

def evaluate(rows: list[dict], cfg: GateConfig = GateConfig(), artifact: str | None = None,
             suite: dict[str, str] | None = None, train: list[str] | None = None, trained: bool = True,
             shadow: list[dict] | None = None) -> dict:
    """rows: {"item", "family", "arm": "base"|"tuned", "seed", "temperature", "valid", "success", "artifact"}."""
    gates: dict[str, dict] = {}
    by: dict[tuple[str, str], dict] = {}
    family: dict[str, str] = {}
    problems = []
    nonbool = dup = 0
    for r in rows:
        if r["arm"] not in ("base", "tuned"):
            raise ValueError(f"arm must be base or tuned: {r!r}")
        if not isinstance(r.get("valid"), bool) or not isinstance(r.get("success"), bool):
            nonbool += 1
        slot = by.setdefault((r["arm"], str(r["item"])), {})
        key = (r.get("seed"), r.get("temperature"))
        if key in slot:
            dup += 1
        slot[key] = r
        family[str(r["item"])] = str(r.get("family", "-"))
    if nonbool:
        problems.append(f"{nonbool} rows have non-boolean valid/success (a string like 'false' is not evidence)")
    if dup:
        problems.append(f"{dup} duplicate (arm, item, seed, temperature) rows")
    base_items = {i for a, i in by if a == "base"}
    tuned_items = {i for a, i in by if a == "tuned"}
    items = sorted(base_items & tuned_items)
    if base_items != tuned_items:
        problems.append(f"{len(base_items ^ tuned_items)} items are run in only one arm")
    unpaired = [i for i in items if set(by[("base", i)]) != set(by[("tuned", i)])]
    if unpaired:
        problems.append(f"{len(unpaired)} items have different (seed, temperature) runs per arm, e.g. {unpaired[0]}")
    if len(items) < cfg.min_items:
        problems.append(f"{len(items)} paired items < {cfg.min_items} (minimum detectable gain "
                        f"≈ {minimum_detectable(max(len(items), 2)):.2f} at 20 % discordance)")
    shas = {r.get("artifact") for r in rows if r["arm"] == "tuned"}
    if len(shas) != 1 or None in shas:
        problems.append(f"tuned rows name {len(shas - {None})} artifact(s); exactly one served artifact is required")
    elif artifact is not None and shas != {artifact}:
        problems.append(f"tuned rows were produced by {next(iter(shas))}, not the served artifact {artifact}")
    if artifact is None:
        problems.append("served artifact sha not pinned: pass artifact=<sha>")
    leak, unchecked = [], False
    if trained and (suite is None or train is None):
        unchecked = True
    elif trained:
        absent = [i for i in items if i not in suite]
        if absent:
            problems.append(f"{len(absent)} evaluated items are absent from the suite (leak check would be vacuous)")
        if not train:
            problems.append("trained=True but the training rows are empty")
        leak = leaks(suite, train, cfg)
        if leak:
            problems.append(f"{len(leak)} held-out items appear in the training data, e.g. {leak[0]}")
    gates["G0"] = {"pass": False if problems else (None if unchecked else True),
                   "problems": problems + (["leakage not checked: pass the suite and the training rows "
                                            "(or declare that the model was not trained)"] if unchecked else []),
                   "paired_items": len(items), "leaks": leak[:20],
                   "artifact": next(iter(shas)) if len(shas) == 1 else None}

    def per_item(arm, key):
        return {i: sum(bool(r[key]) for r in by[(arm, i)].values()) / len(by[(arm, i)]) for i in items}

    if items:
        vb, vt = per_item("base", "valid"), per_item("tuned", "valid")
        sb, st = per_item("base", "success"), per_item("tuned", "success")
        dv = [vt[i] - vb[i] for i in items]
        ds = [st[i] - sb[i] for i in items]
        mean_v, low_v = paired_lower_bound(dv, cfg.alpha)
        gates["G1"] = {"pass": low_v > -cfg.validity_margin, "base": sum(vb.values()) / len(items),
                       "tuned": sum(vt.values()) / len(items), "delta": mean_v, "lower_bound": low_v,
                       "margin": cfg.validity_margin}
        # exact binomial in both paths: multi-seed means reduce to per-item signs, never an asymptotic z
        single = all(len(by[("base", i)]) == 1 for i in items)
        b = sum(1 for i in items if sb[i] > st[i])
        c = sum(1 for i in items if st[i] > sb[i])
        p = binom_upper_tail(c, b + c)
        method = "exact McNemar" if single else "exact sign test on per-item means"
        disc = sum(1 for d in ds if d != 0) / len(items)
        gates["G2"] = {"pass": p < cfg.alpha and sum(ds) > 0, "base": sum(sb.values()) / len(items),
                       "tuned": sum(st.values()) / len(items), "delta": sum(ds) / len(items), "p": p,
                       "method": method, "base_only": b, "tuned_only": c, "discordance": disc,
                       "minimum_detectable": minimum_detectable(len(items), max(disc, 0.01)) if len(items) > 1 else None}
        fams: dict[str, list[float]] = {}
        for i, d in zip(items, ds):
            fams.setdefault(family[i], []).append(d)
        worst = min(fams.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
        gates["G3"] = {"pass": all(sum(v) / len(v) >= -cfg.family_drop for v in fams.values()),
                       "worst_family": worst[0], "worst_delta": sum(worst[1]) / len(worst[1]),
                       "families": {f: {"n": len(v), "delta": sum(v) / len(v)} for f, v in sorted(fams.items())}}
    else:
        for g in ("G1", "G2", "G3"):
            gates[g] = {"pass": None, "problems": ["no paired items"]}
    if shadow:
        changed = sum(1 for s in shadow if " ".join(str(s["base"]).split()) != " ".join(str(s["tuned"]).split()))
        rho = changed / len(shadow)
        gates["G4"] = {"pass": rho <= cfg.shadow_budget, "rho": rho, "budget": cfg.shadow_budget,
                       "decisions": len(shadow)}
    else:
        gates["G4"] = {"pass": None, "problems": ["no shadow run: decisions on unscored traffic were not compared"]}
    results = [g["pass"] for g in gates.values()]
    verdict = "REJECT" if False in results else "INCOMPLETE" if None in results else "ACCEPT"
    return {"verdict": verdict, "gates": gates, "config": cfg.__dict__, "trained": trained}


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
