"""Public-safe cross-trajectory research registry for kgirl.

Consolidates the verified mathematical, empirical, and architectural state across kgirl's
research and engineering trajectories, tagged strictly by Evidence Level (L0 established,
L1 extrapolation/small-scale measurement, L2 open empirical hypothesis, L3 speculative)
together with recurring mathematical invariants and documented dead ends.

Contains zero personal data, credentials, or host-specific absolute filesystem paths.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class TrajectoryRecord:
    id: str
    name: str
    cluster: str
    package_or_doc: str
    evidence_level: str
    summary: str
    verified_results: Tuple[str, ...]
    open_or_dead_ends: Tuple[str, ...]
    motifs: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


INVARIANTS: Tuple[str, ...] = (
    "Contractive self-similarity and cross-scale closure (Hutchinson W_1, EFL local 3-scale closure, MF-DFA, HoloMemory fractal D=22.45-28).",
    "Phase coherence, order parameters, and bifurcations (Kuramoto PC_res, IWME closed-loop attention pitchfork/flip/Neimark-Sacker, Vessel CKA, Bloom sentinel, Gardner PLL).",
    "Boundary-bulk separation and tamper-evident invariants (reflective adjunctions tau o pi ~= Id, SHA-256 hash-chained MatrixDB, discardable Guild session deltas).",
    "Deterministic chaos and surrogate-calibrated inference (fractional-seed tauls.chaos, self-calibrated surrogate bands, matched-parameter MDL/KL, exact McNemar & e-values).",
    "Fail-closed engineering and anti-Goodhart discipline (monotone int8 fallback, thermal guards, pessimistic ensemble support bounds, audit probes, negative-result ledgers).",
)

DEAD_ENDS: Tuple[str, ...] = (
    "Local 7B/14B models acting as reviewers of swarm winners.",
    "Down-weighting vector search in RRF hybrid fusion.",
    "Using a larger code model as the default route (zero round-5 drill gain).",
    "Counting the BLOCKED gate as a win.",
    "The five-part edit-loop fix.",
    "Pre-studying the repository before starting a task.",
    "Trusting verifier passes or full test suites as merge gates (28-36% of passing winners were wrong upon reading).",
    "EFL v1.0 eq. (4.10) eigenvector-max coherence (inverted identical vs orthogonal; NaN on antipodal).",
    "Geometry-only Vessel steering or speed-only RSI self-tuning (Goodharted voice fidelity).",
    "Unconstrained MAP-Elites optimization on a single surrogate (8.7 SD extrapolation gaming in Neutronics).",
    "Plain TA-ULS continuation past step 4500 without LGD-LR, or int4_outlier quantization (+0.1080 nats penalty).",
)

TRAJECTORIES: Tuple[TrajectoryRecord, ...] = (
    TrajectoryRecord(
        id="efl",
        name="Emergent Fractal Law (EFL v2.0)",
        cluster="theory_and_audits",
        package_or_doc="src/kgirl/efl, docs/efl/EFL_v2_Rewritten.tex",
        evidence_level="L0 (core math/PDE/closure) / L2 (real data) / L3 (3^627 & wake phenomenology)",
        summary="Repaired formulation of EFL uniting Hutchinson W_1 contractions, reflective observation adjunctions, local 3-scale + 4-cell closure, regularized wake-field PDEs (B1-B8), and Kuramoto AI coherence.",
        verified_results=(
            "12/12 recomputed L0 checks (E01-E12) pass from scratch.",
            "Fixes categorical typing, A_infinity counterexample, D_eff=1, wake B1-B8, and V46 coherence.",
            "Local 3-scale closure + self-calibrated 4-cell protocol resolves NEGSKIP, NLSKIP, QUAD, CUBE.",
        ),
        open_or_dead_ends=(
            "No real-world multiscale dataset tested yet (L2).",
            "3^627 capacity metaphor and consciousness wake ontology remain strictly L3.",
        ),
        motifs=("hutchinson", "closure", "wake_pde", "kuramoto", "adjunction"),
    ),
    TrajectoryRecord(
        id="iwme",
        name="IWME Phase 0-4 Formal Rehabilitation",
        cluster="theory_and_audits",
        package_or_doc="src/kgirl/iwme, research/iwme/IWME_Phase0-3.tex",
        evidence_level="L0 (62 checks, 70 tests) / L2 (physical parametric hypothesis)",
        summary="Controlled POMDP core separating observation from actuation, observational equivalence (Prop P1), closed-loop attention bifurcations, persistence after decoupling, and adversarial audits of Sources B-E.",
        verified_results=(
            "62/62 verification checks (V01-V62) and 70 unit tests pass.",
            "Closed-loop attention pitchfork at T_c=1, algebraic slowing (3/2 rho t)^0.5, hysteresis exponent 1.975.",
            "IRT 3-manifold recomputed via 3 routes (3e-6 agreement): two-signed curvature refutes uniform negative claim.",
            "Persistence-after-decoupling R_persist separates EMA (1.5e-10 bits at lag 60) from accumulator (2.68 bits).",
        ),
        open_or_dead_ends=(
            "Parametric advantage of (T, rho) attention-memory on real physical systems is untested (L2).",
            "Source D Walsh/mod-3 checks and Source E 29-root/Thomson-ring/mass-gap claims refuted.",
        ),
        motifs=("pomdp", "pitchfork", "irt", "persistence", "audit"),
    ),
    TrajectoryRecord(
        id="efl_iwme_study",
        name="Pre-Registered EFL-IWME Cascade Study",
        cluster="theory_and_audits",
        package_or_doc="research/ (pre-registered EFL-IWME cascade study)",
        evidence_level="L0 (30 checks, 119 tests) / L2 (real multiscale data open)",
        summary="Isolated pre-registered validation of attention-memory cascades (depth 16, 65,536 strings) and 8-scale layered EFL closure across ChaosRNG and PCG64 replications.",
        verified_results=(
            "10/11 pre-registered hypotheses replicated across independent ChaosRNG and PCG64 streams.",
            "AM (k=3) beat matched MC1 (k=3) 12/12 on G2/G3 and won 12/12 zero-shot interventions I1-I5.",
            "EFL chain (k=15) beat full (k=36) 12/12 on ADJ; SKIP and NL detected 12/12.",
        ),
        open_or_dead_ends=(
            "A5(iii) failed replication (5.2x -> 3.7x) due to dividing by noise-level defect.",
            "Exploratory limits exposed NEGSKIP, NLSKIP, QUAD, and CUBE boundaries (repaired in kgirl.efl).",
            "Held out of src/kgirl promotion until a real measured dataset is evaluated (L2).",
        ),
        motifs=("closure", "mdl", "interventions", "copula", "preregistration"),
    ),
    TrajectoryRecord(
        id="crd_qincrs",
        name="Cognitive Renewal Dynamics (CRD) & QINCRS",
        cluster="bio_coherence",
        package_or_doc="research/Cognitive_Renewal_Dynamics_FINAL.tex",
        evidence_level="L0-L1 (synthetic Kuramoto/RK4) / L2 (EEG & THz-TDS wet-lab)",
        summary="Rhythmic S(t) <-> Pi coherence renewal across 5 EEG bands, Ising broken-band recovery, Collapse Integrity Auditing, and 7-role council THz bio-resonance models.",
        verified_results=(
            "Synthetic 5-band Kuramoto recovery: RMSE 0.12, r=0.89, 92% audit pass, 8.2 ms latency.",
            "QINCRS 7-role council PDE preserves safety floor kappa >= 0.15; CollapseIntegrityAuditor wired into Soup.",
        ),
        open_or_dead_ends=(
            "7-week human 64-ch EEG protocol and rat hippocampal THz-TDS wet-lab checks remain unexecuted (L2).",
            "Planetary coherence and 1/7 phason drafts contain placeholder references/grants (L3).",
        ),
        motifs=("kuramoto", "renewal", "collapse_audit", "thz", "council"),
    ),
    TrajectoryRecord(
        id="tauls",
        name="TA-ULS v2, LGD-LR & KGIRL HoloMemory Lifecycle",
        cluster="ml_engines",
        package_or_doc="src/kgirl/tauls, docs/tauls/",
        evidence_level="L0-L1 (60.9M local checkpoint & lifecycle verified) / L2 (blind coding quality)",
        summary="Causal byte-BPE TA-ULS transformer with EntropyRegulator, TwoLevelControl, CausalKFP, LGD-LR optimizer, 1M-state fractal HoloMemory, and monotone-gated atomic generation promotion.",
        verified_results=(
            "4,800-step LGD-LR dropped full 631,808-token val NLL 2.8543 -> 2.6771 (ppl 17.36 -> 14.54).",
            "1M-state HoloMemory added +0.1856 bpt all / +0.1447 bpt novel (intrinsic fractal D=22.45).",
            "Monotone gate rejected int4_outlier (+0.1080 nats) and promoted int8_outlier (3.94x, 2.6778 val).",
        ),
        open_or_dead_ends=(
            "Tiny 0.65M CPU runs: plain beat TA-ULS (-0.27 nats); stablemax, HRM 2x2, and inject_norm hurt.",
            "Multi-round distillation beyond Round 1 overfit copied text; blind 10-prompt coding read open (L2).",
        ),
        motifs=("holographic_memory", "fractal_dimension", "monotone_gate", "chaos_rng", "matrixdb"),
    ),
    TrajectoryRecord(
        id="vessel",
        name="Vessel & Autopilot Identity Container",
        cluster="ml_engines",
        package_or_doc="src/kgirl/vessel, docs/vessel/",
        evidence_level="L0-L1 (33k MLP verified) / L2 (10M+ scaling) / L3 (consciousness hosting)",
        summary="Substrate-independent model identity I = C * F combining invariant centered-Gram CKA and cross-vocab byte voice KL, Schmitt-trigger steering, MatrixDB SHA-256 ledger, and RSI 0-4 Autopilot.",
        verified_results=(
            "CKA invariance verified to 2.2e-16 across permutation/rotation/scale/translation/embedding.",
            "Live-distillation migration succeeded across widths (64->96 drift 0.04-0.098; 64->40 drift 0.080).",
            "RSI 3-4 held foreign skill (4.62-4.66 vs 5.66) and cut repair cost 510 -> 50-128 steps.",
        ),
        open_or_dead_ends=(
            "Geometry-only steering failed native loss; speed-only self-tune Goodharted voice fidelity.",
            "Shared Adam moments exploded repair steps (130->730), fixed by per-episode resets.",
        ),
        motifs=("cka", "identity", "matrixdb", "steering", "anti_goodhart"),
    ),
    TrajectoryRecord(
        id="nihiline",
        name="Nihiline Dual-Marker c-BPE-ECL Assay",
        cluster="applied_science",
        package_or_doc="src/kgirl/nihiline, docs/nihiline/",
        evidence_level="L0-L1 (patent arithmetic & packing physics) / L2 (wet-lab pulsing)",
        summary="Deterministic modeling of CN121933729A live-cell MCF-7 CEA/AFP c-BPE-ECL detection, steric packing limits, pulsed anode fouling, Bloom decoherence sentinel, and wrapped lattice vortices.",
        verified_results=(
            "Shared ~168-188 a.u. blank+3sigma scar resolved printed patent typo '44703 4473' to 4473.",
            "300 nm probe steric ceiling (~9.7k vs 124k CEA) predicts ~9x signal ratio instead of 148x mass ratio.",
            "Fixed legacy unwrapped plaquette telescoping bug in wrapped_charge (~6 vortices recovered).",
        ),
        open_or_dead_ends=(
            "AFP ng/mL LOD (592.2 a.u. scar) flagged as patent outlier; ~40% off-time pulse optimum awaits wet-lab (L2).",
        ),
        motifs=("vorticity", "bloom_sentinel", "patent_audit", "optimization"),
    ),
    TrajectoryRecord(
        id="resonance",
        name="Resonance Scaling, Topology, PLL & Spiking",
        cluster="applied_science",
        package_or_doc="src/kgirl/resonance, docs/resonance/",
        evidence_level="L0-L1 (verified estimators & Vessel signal) / L2 (generalization)",
        summary="Rebuilt mathematically valid DFA/dyadic MF-DFA, Prim MST H_0 persistence, Gardner 2nd-order PLL, and constant-Q Izhikevich CFAR banks after discarding 8 bogus legacy RVSE v2.1 components.",
        verified_results=(
            "DFA (0.501/1.506), dyadic MF-DFA (width 1.1239), H_0 MST, PLL (SNR 1 lock), CFAR (0.5% accuracy) verified.",
            "Persona imprinting widened Vessel voice-surprisal Delta_alpha 0.19 -> 0.50-0.66 (>5 sigma).",
        ),
        open_or_dead_ends=(
            "Refuted cadence hypothesis: sentence lengths (34-80 B) never dominate (all peak at 2-2.5 B).",
            "Discarded fake QuantumCircuit, aliased THz wavelets, bogus trefoil linking, and hardcoded Betti numbers.",
        ),
        motifs=("multifractal", "topology", "pll", "spiking", "triage"),
    ),
    TrajectoryRecord(
        id="life",
        name="Algorithmic Life & Harness Metabolism",
        cluster="applied_science",
        package_or_doc="src/kgirl/life, docs/life/",
        evidence_level="L0-L1 (exact equilibria & swarm stagger) / L2 (live workflow benefit)",
        summary="Repaired 9-variable thermodynamic organism model with exact exponential integration, Landauer/nonnegative entropy ledger, closed-form E_crit, and Hermes-wired swarm/forgetting control.",
        verified_results=(
            "Fixed 4 simulator bugs and 2 appendix math errors; closed-form F*=34.83, O*=0.9756 match within 0.1%.",
            "Analytic E_crit=0.0665 brackets collapse; staggered swarms cut expected cost 180 -> 127.5 agent*s.",
        ),
        open_or_dead_ends=(
            "Ablation proved self-model R and complexity C are currently diagnostic-only (zero functional effect).",
            "R rises under starvation because a dead system is trivially predictable.",
        ),
        motifs=("thermodynamics", "equilibria", "swarm_control", "ablation"),
    ),
    TrajectoryRecord(
        id="neutronics_nurea",
        name="Neutronics Surrogate & NuRea Matrix Backend",
        cluster="applied_science",
        package_or_doc="src/kgirl/neutronics, src/kgirl/nurea_backend.py",
        evidence_level="L0 (24k PWR CV & closed-form operators) / L2 (evolved lattice transport check)",
        summary="Closed-form Chebyshev/Legendre/SVD matrix server plus 39-rod PWR lattice ridge surrogates and pessimistic-ensemble MAP-Elites fuel loading search.",
        verified_results=(
            "NuRea telemetry proved file rod order is white noise (deg-8 Chebyshev RMS 1.089 wt%).",
            "Max-type ridge surrogate hit k_inf 24.9 pcm (R^2=0.9997) and PPPF Delta_R^2=+0.0498 (15/15 folds).",
            "Pessimistic ensemble + 3 SD support penalty defeated 8.7 SD surrogate gaming (+0.135 optimism gap).",
        ),
        open_or_dead_ends=(
            "Evolved in-support candidate (PPPF 1.423 vs 1.527 simulated) awaits verification in real lattice transport code (L2).",
        ),
        motifs=("ridge_surrogate", "anti_goodhart", "linear_algebra", "map_elites"),
    ),
    TrajectoryRecord(
        id="eos_moe_evolve",
        name="SEQUENCE-MoE & Evolve Chaos QD Engine",
        cluster="ml_engines",
        package_or_doc="src/kgirl/eos_moe, src/kgirl/evolve",
        evidence_level="L0 (CRT/SHA-256 seals & MAP-Elites mechanics) / L2-L3 (illustrative corpus)",
        summary="Deterministic CPU Tier-A prime-CRT router over immutable MatrixDB seals and vectorized chaos-driven MAP-Elites quality-diversity search.",
        verified_results=(
            "Exact Fraction dyadic entropy, 12-prime CRT mod 7,420,738,134,810, fail-closed G0-G4 certification.",
            "MAP-Elites mapped ECL viability-sensitivity Pareto front (0.35 vs 0 continuous) and Life C_eff.",
        ),
        open_or_dead_ends=(
            "Guild §10 found lag-64/1024 chi-square failures and integer-seed collisions in evolve.ChaosRNG -> fractional-seed tauls.chaos.",
            "EOS-MoE dyadic next_token blocks are L3 illustrative constructions, not measured logits.",
        ),
        motifs=("crt", "chaos_rng", "map_elites", "fail_closed", "matrixdb"),
    ),
    TrajectoryRecord(
        id="harness_mind_helix",
        name="kgirl Harness (Atlas, Soup, Jev, Mind, Helix, Holo, Nexus)",
        cluster="agent_harness",
        package_or_doc="src/kgirl/harness, docs/harness/",
        evidence_level="L0-L1 (offline suites) / L2 (live end-to-end task gains)",
        summary="Local-first stdlib personal coding assistant combining AST/RRF repo indexing, regularized Soup memory, Meeseeks Jev swarms, deterministic HELIX-9 code auditing, and content-addressed Holo stores.",
        verified_results=(
            "Atlas indexes 33+ repos in ~15s; 117 offline Helix tests pass; calc-fixture Intuition cut calls 7->1.",
            "CodeWatch fingerprinting, transport secret shielding, and pagination bounds hardened in Console.",
        ),
        open_or_dead_ends=(
            "7B multi-candidate Builder scored 2/20 by reading (tied single-shot at 13-14x latency).",
            "Helix/Soup/Holo live quality vs plain calls remains open (L2); ~280 pre-push privacy-gate items remain.",
        ),
        motifs=("atlas", "soup", "helix", "holo", "local_first"),
    ),
    TrajectoryRecord(
        id="temper_guild",
        name="TEMPER & Guild Statistical Governors",
        cluster="governance",
        package_or_doc="src/kgirl/temper, src/kgirl/guild, docs/{temper,guild}/",
        evidence_level="L0-L1 (exact power, M0 audit N1-N15, 32 CPU tests)",
        summary="Pre-registered statistical promotion gates (exact unconditional McNemar n>=219, anytime-valid mixture e-values), discardable session deltas, and adversarial M0 auditing.",
        verified_results=(
            "TEMPER guard verified by 76 mutation subtests; exact McNemar power replaced under-sized Connor table.",
            "Guild M0 cataloged 15 concrete inherited defects (N1-N15) and landed a 32-test CPU foundation (KGIRL_GUILD=off).",
        ),
        open_or_dead_ends=(
            "A regex solved 240/240 of TEMPER's Stage-2 suite (N6); GPU probe hit 83C thermal stop in 159s (N15).",
            "Needs >=200 discriminating Jev tasks and full M1 authorization before enabling online adaptation.",
        ),
        motifs=("mcnemar", "e_values", "anti_goodhart", "thermal_guard", "negative_results"),
    ),
)


def query_trajectories(
    query: str = "",
    *,
    cluster: Optional[str] = None,
    evidence: Optional[str] = None,
) -> List[TrajectoryRecord]:
    """Filter trajectories by keyword, cluster, or evidence-level token (e.g. 'L0', 'L2')."""
    q = query.strip().lower()
    cl = cluster.strip().lower() if cluster else None
    ev = evidence.strip().lower() if evidence else None
    hits: List[TrajectoryRecord] = []
    for rec in TRAJECTORIES:
        if cl and rec.cluster.lower() != cl:
            continue
        if ev and ev not in rec.evidence_level.lower():
            continue
        if q:
            hay = " ".join(
                (
                    rec.id,
                    rec.name,
                    rec.cluster,
                    rec.package_or_doc,
                    rec.evidence_level,
                    rec.summary,
                    " ".join(rec.verified_results),
                    " ".join(rec.open_or_dead_ends),
                    " ".join(rec.motifs),
                )
            ).lower()
            if not all(tok in hay for tok in q.split()):
                continue
        hits.append(rec)
    return hits


def format_registry(records: Optional[List[TrajectoryRecord]] = None, *, include_invariants: bool = False) -> str:
    """Render trajectories in a concise plain-text report for CLI / MCP output."""
    recs = list(TRAJECTORIES) if records is None else records
    lines: List[str] = [f"kgirl Research Trajectory Registry ({len(recs)} / {len(TRAJECTORIES)} trajectories):"]
    for rec in recs:
        lines.append(f"\n[{rec.id}] {rec.name}  <{rec.cluster}>")
        lines.append(f"  Evidence: {rec.evidence_level}")
        lines.append(f"  Location: {rec.package_or_doc}")
        lines.append(f"  Summary : {rec.summary}")
        for item in rec.verified_results:
            lines.append(f"    + {item}")
        for item in rec.open_or_dead_ends:
            lines.append(f"    ! {item}")
    if include_invariants:
        lines.append("\nCross-Trajectory Mathematical Invariants:")
        for inv in INVARIANTS:
            lines.append(f"  * {inv}")
        lines.append("\nDocumented Dead Ends (do not retry without new evidence):")
        for de in DEAD_ENDS:
            lines.append(f"  - {de}")
    return "\n".join(lines)
