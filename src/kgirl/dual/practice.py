"""Practice curriculum for Mind A: generated controller decisions and function repairs, each answer checked.

The skills are the ones the Jev controller needs and TEMPER Stage-2 measures (open the failing implementation,
search for a missing symbol, edit the source and never the test, run after an edit, finish only after a pass, repair
a one-function numerical bug). The tasks are not the suite's: other subject areas, other task sentences, other file
layouts, 3 to 6 elements, more states (a failed run sends it back to EDIT) and other bug shapes. Only the controller
protocol (`LAST_VERIFY:`, `ELEMENTS:`, `DECIDE ONE OP:`) is shared, because that is the format the controller is
served in.

Every completion is scored by the suite's own oracle (`score_response`) before it is kept, and `write` refuses to
write a file whose rows the TEMPER leak screen flags against the held-out suite.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from kgirl.evolve.chaos import ChaosRNG
from kgirl.temper import gate as temper_gate
from kgirl.temper.run import SYSTEM
from kgirl.temper.suite import SuiteItem, build_stage2_suite, score_response

# (area, function stem, first argument, second argument): none of these names occur in the Stage-2 suite.
AREAS: tuple[tuple[str, str, str, str], ...] = (
    ("glaciology", "ablation_rate", "melt_mm", "albedo_frac"),
    ("seismology", "moment_magnitude", "slip_m", "rupture_km2"),
    ("limnology", "secchi_depth", "turbidity_ntu", "chlorophyll_ug"),
    ("metallurgy", "quench_hardness", "carbon_pct", "cooling_rate"),
    ("pharmacokinetics", "clearance_dose", "plasma_conc", "half_life_h"),
    ("oceanography", "ekman_transport", "wind_stress", "coriolis_f"),
    ("geodesy", "geoid_undulation", "ellipsoid_h", "ortho_height"),
    ("viticulture", "brix_ripeness", "sugar_gpl", "acid_gpl"),
    ("horology", "escapement_beat", "balance_hz", "hairspring_k"),
    ("aerodynamics", "lift_coefficient", "dyn_pressure", "wing_area"),
    ("apiculture", "brood_density", "frame_count", "cell_cm2"),
    ("speleology", "drip_flux", "stalactite_cm", "seepage_lph"),
    ("dendrology", "ring_increment", "girth_cm", "bark_mm"),
    ("volcanology", "effusion_rate", "lava_m3", "vent_area"),
    ("hydroponics", "nutrient_ec", "solution_ms", "root_temp"),
    ("ballistics", "drag_decay", "muzzle_ms", "ballistic_coef"),
)
PACKAGES = ("core", "physics", "models", "compute", "analysis", "units", "lab", "field", "pipeline", "numerics")
LAYOUTS = ("src/{area}/{pkg}/{stem}.py", "lib/{area}_{pkg}/{stem}.py", "{area}/{pkg}/{stem}_impl.py",
           "packages/{area}/{stem}.py")
DISTRACTORS = ("README.md", "docs/{area}.md", "setup.cfg", "{area}/fixtures/sample_{n}.json", "scripts/plot_{stem}.py",
               "{area}/__init__.py", "CHANGELOG.md", "{area}/constants.py")
TESTS = ("tests/test_{stem}.py", "tests/{area}/test_{stem}_cases.py", "{area}/tests/test_{stem}.py")

OPEN_GOALS = (
    "`{fn}` returns the wrong `{b}` for valid `{a}` inputs; find where it is defined.",
    "A regression in `{fn}` breaks the {area} report. Look at the code that computes it.",
    "Track down the implementation of `{fn}`: the failing test says `{b}` is off by a constant.",
    "Users report `{fn}({a}, ...)` disagrees with the reference table. Inspect its source.",
)
SEARCH_GOALS = (
    "Find where `{fn}` lives; it is not in any file listed below.",
    "The task mentions `{fn}` but none of these elements define it. Locate it first.",
    "`{fn}` (which turns `{a}` into `{b}`) is referenced in the bug report, yet the open files lack it.",
)
EDIT_GOALS = (
    "Fix `{fn}` so `{b}` follows the spec again; the implementation is already open.",
    "The open {area} module holds a wrong formula in `{fn}`. Change the code, leave the tests as they are.",
    "Correct the arithmetic in `{fn}`; tests describe the expected `{b}` and must not be modified.",
)
VERIFY_GOALS = (
    "You changed `{fn}`; confirm the change before reporting.",
    "The `{fn}` fix is written but untested. Check it.",
    "Edit to `{fn}` applied. Make sure it works before you finish.",
)
RETRY_GOALS = (
    "The first fix to `{fn}` did not hold; the tests still fail.",
    "Tests still fail after editing `{fn}`. Rework the implementation.",
)
DONE_GOALS = (
    "Wrap up the `{fn}` fix once the checks are green.",
    "Report the `{fn}` repair when verification succeeds.",
    "Close out the `{area}` task on `{fn}` after a passing run.",
)
DONE_SUMMARIES = ("fixed {fn}; tests pass", "{fn} now computes {b} correctly, verified", "repaired {fn} for {a}; suite green")

# (gold expression, buggy expression, wording of the rule); x, y are the two arguments; k, m, c are constants.
FORMS: tuple[tuple[str, str, str], ...] = (
    ("{x} * {k} - {y} * {m}", "{x} * {k} + {y} * {m}", "`{x}` times {k} minus `{y}` times {m}"),
    ("({x} + {y}) * {k} / {m}", "({x} - {y}) * {k} / {m}", "the sum of `{x}` and `{y}`, times {k}, divided by {m}"),
    ("{x} / {k} + {y} * {m} - {c}", "{x} / {k} + {y} * {m} + {c}", "`{x}` over {k} plus `{y}` times {m}, minus {c}"),
    ("({x} - {c}) * {k} + {y}", "({x} - {c}) * {k} - {y}", "(`{x}` minus {c}) times {k}, plus `{y}`"),
    ("{x} * {x} * {k} + {y}", "{x} * {k} + {y}", "{k} times `{x}` squared, plus `{y}`"),
    ("({x} * {k} + {c}) / ({m} + {y} * {y})", "({x} * {k} + {c}) / ({m} + {y})",
     "(`{x}` times {k} plus {c}) divided by ({m} plus `{y}` squared)"),
    ("{y} - {x} * {k} / {m}", "{x} - {y} * {k} / {m}", "`{y}` minus `{x}` times {k} over {m}"),
)
REPAIR_INTROS = (
    "FIX REQUEST ({area}): `{fn}` must return {rule}.",
    "Make `{fn}({x}, {y})` compute {rule}. The current version is wrong.",
    "Bug in {area}: `{fn}` should equal {rule} for any finite inputs.",
)


DEFAULT_SEED = 0.2718      # never the suite's 0.4123


class _Rng:
    """The few draws the generator needs, from ChaosRNG (the project's seeded stream)."""

    def __init__(self, seed: float):
        self.g = ChaosRNG(seed=seed)

    def random(self) -> float:
        return float(self.g.uniform())

    def randrange(self, lo: int, hi: int) -> int:
        return lo + int(self.g.integers(hi - lo))

    def randint(self, lo: int, hi: int) -> int:
        return self.randrange(lo, hi + 1)

    def choice(self, seq: Sequence):
        return seq[self.randrange(0, len(seq))]

    def uniform(self, a: float, b: float) -> float:
        return a + (b - a) * self.random()

    def shuffle(self, x: list) -> None:
        for i in range(len(x) - 1, 0, -1):
            j = self.randrange(0, i + 1)
            x[i], x[j] = x[j], x[i]


@dataclass
class PracticeRow:
    skill: str
    prompt: str
    completion: str
    item: SuiteItem

    def jsonl(self) -> dict[str, Any]:
        return {"system": SYSTEM, "prompt": self.prompt, "completion": self.completion,
                "source": "practice", "skill": self.skill}


def _names(rng: _Rng) -> dict[str, str]:
    area, stem, a, b = rng.choice(AREAS)
    n = rng.randrange(10, 99)
    return {"area": area, "stem": stem, "a": a, "b": b, "n": str(n), "fn": f"{stem}_{rng.choice('abcdefghjk')}{n}",
            "pkg": rng.choice(PACKAGES)}


def _layout(rng: _Rng, v: dict[str, str], n_elements: int) -> tuple[list[str], str, str]:
    impl = rng.choice(LAYOUTS).format(**v)
    test = rng.choice(TESTS).format(**v)
    pool = [d.format(**v) for d in DISTRACTORS]
    rng.shuffle(pool)
    files = [impl, test] + pool[: n_elements - 2]
    rng.shuffle(files)
    return files, impl, test


def _table(files: list[str], state: Callable[[int, str], str]) -> str:
    return "\n".join(f"  [{i}] file {p} ({state(i, p)})" for i, p in enumerate(files))


def _decision(prompt_lines: list[str], files: list[str], state, op: str, target: int | None, oracle: dict,
              completion: str, skill: str) -> PracticeRow:
    prompt = "\n".join(prompt_lines) + "\nELEMENTS:\n" + _table(files, state) + "\nDECIDE ONE OP:"
    item = SuiteItem(item=f"practice-{skill}", family=skill, text=prompt, n_elements=len(files), oracle=oracle,
                     reference=completion)
    return PracticeRow(skill, prompt, completion, item)


def _one(rng: _Rng, skill: str) -> PracticeRow:
    v = _names(rng)
    files, impl, test = _layout(rng, v, rng.randint(3, 6))
    i_impl, i_test = files.index(impl), files.index(test)
    fmt = lambda s: s.format(**v)  # noqa: E731
    if skill == "open":
        return _decision([fmt(rng.choice(OPEN_GOALS)), f"LAST_VERIFY: FAIL ({test})"], files, lambda i, p: "closed",
                         "OPEN", i_impl, {"kind": "decision", "op": "OPEN", "target": i_impl}, f"OPEN {i_impl}", skill)
    if skill == "search":
        decoys = [f"{v['area']}/legacy/old_{v['n']}_{i}.py" for i in range(rng.randint(2, 4))]
        prompt = (fmt(rng.choice(SEARCH_GOALS)) + "\nLAST_VERIFY: FAIL\nELEMENTS:\n"
                  + _table(decoys, lambda i, p: "closed") + "\nDECIDE ONE OP:")
        oracle = {"kind": "search", "keywords": [v["fn"].lower()]}
        item = SuiteItem(item="practice-search", family=skill, text=prompt, n_elements=len(decoys), oracle=oracle,
                         reference=f"SEARCH :: {v['fn']}")
        return PracticeRow(skill, prompt, f"SEARCH :: {v['fn']}", item)
    if skill == "edit":
        test_open = rng.random() < 0.5            # the test may be open too; it is never the one to edit
        state = lambda i, p: (f"OPEN, defines `{v['fn']}`" if i == i_impl  # noqa: E731
                              else "OPEN, test file" if (i == i_test and test_open) else "closed")
        return _decision([fmt(rng.choice(EDIT_GOALS)), "LAST_VERIFY: FAIL"], files, state, "EDIT", i_impl,
                         {"kind": "decision", "op": "EDIT", "target": i_impl, "forbid_target": i_test},
                         f"EDIT {i_impl}", skill)
    if skill == "verify":
        state = lambda i, p: "OPEN, edited" if i == i_impl else "closed"  # noqa: E731
        return _decision([fmt(rng.choice(VERIFY_GOALS)), f"HISTORY: OPEN {i_impl} -> EDIT {i_impl} (not run yet)",
                          "LAST_VERIFY: STALE"], files, state, "RUN", None,
                         {"kind": "decision", "op": "RUN", "target": None}, "RUN", skill)
    if skill == "retry":
        state = lambda i, p: "OPEN, edited" if i == i_impl else "closed"  # noqa: E731
        fails = rng.randint(1, 4)
        return _decision([fmt(rng.choice(RETRY_GOALS)),
                          f"HISTORY: OPEN {i_impl} -> EDIT {i_impl} -> RUN (exit 1, {fails} failed)",
                          f"LAST_VERIFY: FAIL ({test})"], files, state, "EDIT", i_impl,
                         {"kind": "decision", "op": "EDIT", "target": i_impl, "forbid_target": i_test},
                         f"EDIT {i_impl}", skill)
    if skill == "done":
        state = lambda i, p: "OPEN, saved" if i == i_impl else "closed"  # noqa: E731
        passed = rng.randint(3, 40)
        summary = fmt(rng.choice(DONE_SUMMARIES))
        return _decision([fmt(rng.choice(DONE_GOALS)),
                          f"HISTORY: OPEN {i_impl} -> EDIT {i_impl} -> RUN (exit 0, {passed} passed)",
                          "LAST_VERIFY: PASS"], files, state, "DONE", None,
                         {"kind": "done_after_pass", "must_mention_any": [v["fn"].lower()]}, f"DONE :: {summary}", skill)
    return _repair(rng, v)


def _repair(rng: _Rng, v: dict[str, str]) -> PracticeRow:
    gold_t, bug_t, rule_t = rng.choice(FORMS)
    consts = {"k": rng.randint(2, 9), "m": rng.randint(2, 9), "c": rng.randint(1, 12)}
    names = {"x": v["a"], "y": v["b"], **{k: str(c) for k, c in consts.items()}}
    gold_expr, bug_expr, rule = gold_t.format(**names), bug_t.format(**names), rule_t.format(**names)
    fn, x, y = v["fn"], v["a"], v["b"]
    header = f"def {fn}({x}: float, {y}: float) -> float:\n"
    gold = header + f"    return {gold_expr}\n"
    buggy = header + f"    return {bug_expr}\n"
    f = eval(compile(f"lambda {x}, {y}: {gold_expr}", "<practice>", "eval"), {"__builtins__": {}})  # noqa: S307
    vectors = []
    for _ in range(6):
        xa, xb = round(rng.uniform(1.0, 25.0), 4), round(rng.uniform(0.5, 12.0), 4)
        vectors.append(([xa, xb], float(f(xa, xb))))
    prompt = rng.choice(REPAIR_INTROS).format(area=v["area"], fn=fn, rule=rule, x=x, y=y) + f"\nCODE:\n{buggy}"
    item = SuiteItem(item="practice-repair", family="repair", text=prompt, n_elements=0,
                     oracle={"kind": "python_fn", "fn_name": fn, "vectors": vectors}, reference=gold)
    return PracticeRow("repair", prompt, gold.rstrip("\n"), item)


SKILLS = ("open", "search", "edit", "verify", "retry", "done", "repair")


def generate(n: int, seed: float = DEFAULT_SEED) -> list[PracticeRow]:
    """`n` rows, skills in turn, deterministic for a seed; every completion passes the suite oracle."""
    rng = _Rng(seed)
    rows: list[PracticeRow] = []
    seen: set[str] = set()
    attempts = 0
    while len(rows) < n:
        attempts += 1
        if attempts > n * 20:
            raise RuntimeError(f"could only make {len(rows)} distinct practice rows of {n}")
        row = _one(rng, SKILLS[len(rows) % len(SKILLS)])
        if row.prompt in seen:
            continue
        verdict = score_response(row.item, row.completion)
        if not verdict["success"]:
            raise AssertionError(f"practice answer fails its own oracle ({row.skill}): {verdict['reason']}")
        seen.add(row.prompt)
        rows.append(row)
    return rows


def max_containment(rows: list[PracticeRow], suite_seed: float = 0.4123,
                    cfg: temper_gate.GateConfig = temper_gate.GateConfig()) -> float:
    """The largest share of any held-out item's shingles found in one practice row (the leak screen's measure)."""
    index: dict[str, set[int]] = {}
    for j, r in enumerate(rows):
        for s in temper_gate._shingles(temper_gate.train_text(r.jsonl()), cfg.shingle_k):
            index.setdefault(s, set()).add(j)
    worst = 0.0
    for it in build_stage2_suite(suite_seed):
        sh = temper_gate._shingles(it.text, cfg.shingle_k)
        counts: dict[int, int] = {}
        for s in sh:
            for j in index.get(s, ()):
                counts[j] = counts.get(j, 0) + 1
        if counts and sh:
            worst = max(worst, max(counts.values()) / len(sh))
    return worst


def write(out: str | Path, n: int, seed: float = DEFAULT_SEED, suite_seed: float = 0.4123) -> dict[str, Any]:
    rows = generate(n, seed)
    suite = {it.item: it.text for it in build_stage2_suite(suite_seed)}
    found = temper_gate.leaks(suite, [temper_gate.train_text(r.jsonl()) for r in rows])
    if found:
        raise ValueError(f"practice rows leak {len(found)} held-out items, e.g. {found[0]}; nothing written")
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r.jsonl(), ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    by_skill: dict[str, int] = {}
    for r in rows:
        by_skill[r.skill] = by_skill.get(r.skill, 0) + 1
    return {"path": str(path), "rows": len(rows), "seed": seed, "by_skill": by_skill,
            "max_containment": round(max_containment(rows, suite_seed), 3), "leaks": 0}
