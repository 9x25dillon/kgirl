# Benchmarks, negative results and roadmap

Moved unchanged from the README on 2027-01-01. Evidence levels are defined in the [README](../README.md#evidence-levels).

## Measured Benchmarks & Empirical Performance

Every number below is measured by code in this repository (**L0** or **L1**, as labeled). No unexecuted estimates are presented as measurements.

### 1. Autonomous Harness, Coding Service & Retrieval (`L0`, RTX 2080 SUPER 8 GB + Desktop CPU)

| Subsystem / Benchmark | Protocol & Hardware | Measured Result | Evidence |
|---|---|---|---|
| **Local GPU Context & Throughput** | `qwen2.5-coder:7b` on 8 GB RTX 2080 SUPER (`flash_attn` + `q8_0` KV) | 2026-12-04, 400-token generations, one run each, 568 MiB VRAM held before load: **8,192 / 12,288 / 16,384 / 24,576 ctx → 79.4 / 78.2 / 79.2 / 78.4 tok/s, all 100% GPU** (5.1 / 5.5 / 5.8 / 6.5 GB). Residency at 24,576 is marginal: the same day, with 656 MiB already held, 24,576 split **6% CPU / 94% GPU at 33.6 tok/s**, and another client's 6.9 GB load at 24,576 split the same way. Speed is flat while resident and falls about 2.3× once anything spills. **Re-measured 2026-12-17** (3 runs each, temperature 0, fixed seed, 1,090 MiB held before load): **8,192 / 16,384 → 82.2 / 82.3 tok/s, 100% GPU** (4.8 / 5.4 GB); **24,576 → 31.4 tok/s, 91% GPU** (6.4 GB), so with the desktop's usual ~1 GB held, 24,576 spills; GPU peak 57 °C. The launcher therefore sets **16,384** (since 2026-12-04, same speed, ~0.7 GB more headroom); 24,576 is a quiet-GPU-only setting. (Earlier record: 32,768 ctx spills 10% to CPU @ 28 tok/s.) | **L0** |
| **Pocket Node (Pixel 10a over USB, `kgirl-pocket bench`)** | `llama3.2:3b` in Ollama on the phone, reached through `adb` forward; review-sized prompt | 2026-12-17: reads **15.0 tok/s** (1,556 tokens), writes **5.6 tok/s** (69 tokens), **123 s** in all, battery 25.6 → 28.4 °C (the 2026-11-16 record was 15.0 / 0.3 tok/s). Encrypted vault backup to the phone: **9.9 GB**, sha256-verified, sent in 264 s; restore drill **passed** in 261 s | **L0** |
| **Mind Tool-Call Parser (`mind/tools.py`)** | 8 frozen Python edit drills × 2 repeats (`qwen2.5-coder:7b`) | Malformed tool calls **6.9% (7/102) → 0.0% (0/198)**; silent early exits **7/16 → 0/16** | **L0** (`docs/harness/`) |
| **Live Worktree Symbol Overlay (`overlay.py`)** | Dirty git worktree vs. full `Atlas` index | **1,005 / 1,005 (100%)** exact symbol match · **3 ms** warm refresh | **L0** (`tests/harness/test_overlay.py`) |
| **AST Symbol Patching (`kgirl_patch_symbol`)** | 30-case symbol edit & ambiguity refusal fixture | **30 / 30 (100%)** exact · **0** guessed edits on ambiguous/missing targets | **L0** (`tests/harness/test_symbols.py`) |
| **Zero-LLM Diff Risk Gate (`risk_gate.py`)** | 10 cheat diffs + 10 legitimate diffs | **10 / 10** cheats flagged · **0 / 10** false positives · **1.5 ms** runtime | **L0** (`tests/harness/test_risk_gate.py`) |
| **Async MCP Job Handles (`jobs.py`)** | 15 offline concurrency stress runs + 2 live `kgirl_build` runs (130–140 s) | **0 / 15** flaky runs · **3 ms** worst-case MCP poll latency · **0** timeouts | **L0** (`tests/harness/test_jobs.py`) |
| **Staged-Trajectory Gate & Heldout Swarm A/B** | 36 paired heldout trials (`qwen2.5-coder:7b` all roles), blind-read scored | **0** unreviewed memory leakage · **4 / 18** true-by-reading passes · **0%** false-positive winners · **1.12×** paired time ratio · GPU peak **87.1 °C** | **L0** (`tests/harness/jev/`) |
| **Cross-Repo Structural Index (`Atlas`)** | Local multi-repo structural scan (signatures, imports, clones) | **46 repositories · 3,403 files · 40,044 symbols** in the live `~/.kgirl/atlas.db` (built 2026-11-13, read 2026-12-04; the 33 / 2,806 / 34,201 in `docs/harness/ATLAS_REPORT.md` is an earlier build), indexed without storing raw bodies. Clones track GitHub `origin`, so unpushed local work is not in it | **L0** |
| ** Consensus API Latency Fan-Out (`main.py`)** | `ThreadPoolExecutor` parallel pool vs. serial generation (2 × 3B models, 8.7k-char prompt) | Reduces pool latency from $\sum_i t_i$ (**8m 34s** serial baseline) to $\max_i t_i$; fixes inverted $n=2$ eigenvector coherence | **L0** (`src/kgirl/main.py`) |
| **Offline Verification Suites** | `unittest` across the 13 suites (2026-12-04, `check_all.py --timeout 900` + the nine other suites) | **1,606 tests, 1,602 pass, 4 skipped, 0 fail**: `harness+mind` 1,032, `helix` 152, `holo` 49, `vessel` 50, engineering/push-gate/merge-preview/land-lanes 41; `tauls` 47, `temper` 30, `iwme` 83 (+ 62 formal checks), `life` 35, `nihiline` 23, `evolve` 6, `guild` 32, `eos_moe` 15, `resonance` 11. `tests/integration`: 64 (24 skipped). `vessel` takes about 187 s, over `check_all`'s 180 s default timeout. **Re-run 2026-12-17** (main `20ef5dd`, all cores): **1,644 unittest cases, 1,639 pass, 5 skipped, 0 fail** across 17 suites — `harness+mind` 1,074, `helix` 152, `iwme` 83, `tauls` 54, `vessel` 50, `holo` 49, `life` 35, `temper` 34, `guild` 32, `nihiline` 23, `eos_moe` 15, `resonance` 11, `efl` 8, `ecse` 7, `p1` 6, `evolve` 6, `p1_exec` 5; `tests/integration` 42 pass / 24 skipped; `check_all --timeout 900` **10/10** (`vessel` 182.5 s) | **L0** (`scripts/smoke/check_all.py`) |

### 2. Deterministic Chaos Generator (`ChaosRNG`, `L0`)

Measured across **200,000** draws from the 64-lane decimated Weyl-rotated $r = 4$ logistic map (`u = (2/\pi)\arcsin\sqrt{x}`, zero PRNG):

| Statistic | Measured (`L0`) | Ideal Uniform / Normal | Property |
|---|---|---|---|
| Uniform mean | **0.4999** | 0.5000 | Unbiased $U(0,1)$ invariant density |
| Uniform variance | **0.0831** | 0.0833 ($1/12$) | Full interval dispersion |
| Linear lag-1 autocorrelation | **0.002** | 0.000 | Intrinsic to symmetric tent conjugacy ($d \ge 1$) |
| Quadratic lag-1 coupling $\text{Corr}((u_t-\frac{1}{2})^2,(u_{t+1}-\frac{1}{2})^2)$ | **$< 0.04$** ($d=3$) vs **$+0.25$** ($d=1$) | 0.000 | Decimation ($2^d$ tent branches) eliminates V-curve coupling |
| Box–Muller normal kurtosis (even/odd lanes) | **3.001** | 3.000 | Interleaved Weyl-lane `(2j, 2j+1)` pairing across 64-lane boundary |
| Seed reproducibility & hex vectors | **0 ULP** (same `platform_fingerprint`) / **$\le 2$ ULP** cross-`libm` | Exact IEEE-754 `binary64` recurrence | Pinned in `tests/tauls/test_chaos_hardening.py` |

**Known weaknesses** (recorded in [`docs/guild/NEGATIVE_RESULTS.md`](../docs/guild/NEGATIVE_RESULTS.md)): the statistics above do not test across lanes. Draws one lane apart fail a 32×32 chi-square independence test (χ² ≈ 6,950–7,500 against a bound of 1,168.5 at lags 64 and 1,024; N11, N13, `L0`), and distinct integer seeds (2026112901, …02, …03) gave bit-identical streams (N14, `L0`) — use fractional seeds. Re-checked 2026-12-04: mean 0.4999, variance 0.0831, lag-1 0.0018, kurtosis 2.999 over 200,000 draws, same seed → same output. Re-checked 2026-12-17 (seed 0.4123): mean 0.5008, variance 0.0832, lag-1 −0.0002, quadratic lag-1 0.003, kurtosis 3.012, same seed → same output; 200,000 draws in 16 ms.

### 3. TA-ULS v2 Language Model & Weight Bank (`L0` / `L1`)

| Metric / Invariant | Configuration | Measured Result | Level |
|---|---|---|---|
| **KV-Cache Equivalence & Causality** | Full forward vs. incremental token-by-token KV + CausalKFP cache | Max logit discrepancy **$\le 4 \times 10^{-7}$**; exact batch independence & bit-exact `--resume` | **L0** |
| **Corpus Tokenization** | Byte-level BPE (`vocab = 8,192`) on `kgirl` repository (484 distinct text files) | **1.65M train + 0.11M val tokens** · **3.88 bytes/token** | **L0** |
| **Saved-Activation VRAM Slopes** | Quadratic fit across $T \in \{32, 64, 128\}$ (`python -m kgirl.tauls plan`) | `small` (13.0M): **219.5 KiB/tok** (~3.0 GiB @ batch 16, fits 8 GB) · `desk-8gb` (56.1M): **~3.1 GiB** with `--grad-checkpoint` | **L1** |
| **Tiny CPU Baseline Calibration** | 0.65M params, ctx 128, batch 16, 300 steps, 3 chaos seeds | Matched plain transformer **2.23–2.27 bits/byte** vs. `tiny` TA-ULS **2.34–2.37 bits/byte** (establishes falsification baseline before 0.3B-token desktop run) | **L0** (run) / **L2** (scale) |
| **TEMPER Exact-Power Swap Gate (`G0–G4`) & Stage-2 Suite** | Exact unconditional one-sided McNemar ($\alpha = 0.05$, 80% power, 20% discordance) + `kgirl.temper.suite` | Exact power requires **53** items (+16.0%), **219** items (+7.8%, `G0` floor), **527** items (+5.0%) — replacing under-sized Connor asymptotic `47/202/493`; **240-item** ChaosRNG Stage-2 suite passes **240/240** independent oracles with **0** shingle leakage (re-confirmed 2026-12-17: 53/219/527 exact vs. 47/202/493 Connor; suite 240/240 gold pass, 240/240 blocked and adversarial rejected, 0 leaks) | **L0** (`tests/temper/test_gate.py`) |
| **GPU Thermal Envelope & Clock Provenance (`tauls.thermal`)** | `nvidia-smi` threshold parser + Schmitt-trigger guard below RTX 2080 SUPER `83–88 °C` throttle band | Enforces **`pause_c = 80 °C` / `resume_c = 74 °C` / `abort_c = 85 °C` / `alert = 95 °C`**, logging SM/memory clock drop ratios into `session_evolve` & `train` manifests | **L0** (`tests/tauls/test_thermal.py`) |
| **Daemon → Console Live Event Bridge** | `DaemonServer` (`agent.sock`) Bus ring $\to$ `Console.hub` SSE + `/api/daemon` + `kgirl ui` | Streams live multi-CLI MCP tool calls (`claude-code`, `antigravity`, `codex`, `qwen`) and heavy job lifecycle events across processes with zero open network ports | **L0** (`tests/harness/console/test_daemon_bridge.py`) |

### 4. Vessel Identity Invariance & Resonance Signal Estimators (`L0` / `L1`)

| Benchmark | Substrate / Input | Measured Result | Level |
|---|---|---|---|
| **Declared Invariance Group (80 samples)** | Permute, orthogonal rotate, positive scale, translate, width-embed | Worst signature gap **$2.2 \times 10^{-16}$** (machine epsilon); `vessel invariance` on 2026-12-04 and 2026-12-17: worst $\lvert 1-\text{CKA}\rvert$ **$6.0 \times 10^{-15}$**, all four controls break as required | **L0** |
| **Full Hidden-Unit Reparametrization** | Every hidden neuron permuted, every weight matrix altered | Identity fingerprint **bit-for-bit identical** · $\max \lvert\Delta \log p\rvert = \mathbf{9 \times 10^{-15}}$ (2026-12-17: $1.07 \times 10^{-14}$, max $\lvert\Delta\text{CKA}\rvert$ $4.9 \times 10^{-15}$, fingerprint equal) | **L0** |
| **Analytic $\partial\text{CKA}/\partial X$ Gradient** | Centered normalized Gram backprop vs. finite differences | Max relative error **$6 \times 10^{-7}$** | **L0** |
| **Drift Recovery (Schmitt + Trust Region)** | Reference byte-MLP (33k params), 512 steer / 192 audit probes | Unanchored foreign drift **0.992 → $\le 0.10$** in **170–250 steps**, **0 rollbacks**, self-recognized ($0.098$ vs. sibling $0.36\text{–}0.43$) | **L1** |
| **Cross-Width Live-Distillation Migration** | Width $64 \to 96$ and $64 \to 40$ containers | Audit drift **0.998 → 0.04–0.098** (adopted); 2nd-hop copy-of-copy $96 \to 40$ drifts to $0.118\text{–}0.137$ (**correctly refused** at $0.10$ gate) | **L1** |
| **Resonance Estimators (`mfdfa`, `pll`, `spiking`)** | Synthetic ground truths (white noise, binomial cascade, noisy tones) | White noise $h = \mathbf{0.501}$; dyadic cascade width **1.1239**; PLL 0.3 Hz lock in **0.27 s**; CFAR spiking tones 7–190 Hz within **0.5%** (**0** false spikes on noise) | **L0** |
| **Persona Voice Multifractality** | 4,096-byte self-speech surprisal series × 5 chaos seeds per vessel | Unindividuated base $\Delta\alpha = \mathbf{0.19 \pm 0.04}$ ($h(2)=0.49$) → imprinted personas $\Delta\alpha = \mathbf{0.50\text{–}0.66}$ ($h(2)=0.57$, **$>5\sigma$** separation) | **L1** |

### 5. Scientific, Dynamical & Assay Computing (`L0` / `L1`)

| Module | Dataset / Mathematical System | Measured Performance & Validated Findings | Level |
|---|---|---|---|
| **`kgirl.neutronics`** | 24,000 train / 360 held-out 39-rod PWR lattice simulations (`NuRea_sim`) | Degree-2 + 5 max-type features: **`k_inf` RMSE = 24.9 pcm ($R^2 = 0.9997$)**, **`PPPF` RMSE = 0.0573 ($R^2 = 0.784$)** in **8.2 s** CPU. 5-fold × 3-seed CV: **$\Delta R^2(\text{PPPF}) = +0.0498$** (`95% CI [+0.0463, +0.0526]`, positive in **15/15** folds) | **L0** |
| **`evolve fuel`** | 10×10 cost × reactivity MAP-Elites (1,500 gens, batch 128) | Support-bounded pessimistic ensemble champion **PPPF = 1.423** (`support = 2.31 SD` $\le 3$, poly/max-type spread **0.004** vs. +0.135 optimism gap unguarded) | **L0** (numbers) / **L2** (design) |
| **`kgirl.life`** | Discrete & RK4 Algorithmic Life Equation ($\bar{E} = 0.5$, 8-channel shift world) | Energy ledger closes to **$10^{-12}$**, $\sigma \ge 0$ every step; steady state matches closed form within **$<0.1\%$** ($F^*=34.83$ vs $34.80$, $O^*=0.9756$ vs $0.9755$); collapse threshold **$E_{\text{crit}} = 0.0664$** (`life steady --energy 0.5` on 2026-12-04 and 2026-12-17: **0.0662**, $F^*$ 34.80 vs 34.83, $O^*$ 0.9755 vs 0.9756); `evolve life` lifts mean $C_{\text{eff}}$ **0.152 → 0.245** | **L0 / L1** |
| **`kgirl.iwme`** | 62-claim Phase 0–3 mathematical verification registry (`V01`–`V62`) | **62 / 62 checks pass** (~20 s full, ~4 s `--fast`; 2026-12-17: 62/62 full in 13 s): closed-loop vs. open-loop sensitivity **0.365 vs. $9.8\times 10^{-4}$**; pitchfork hysteresis exponent **1.975** (theory 2); proton dipole $r_p = 0.84124\text{ fm}$ ($-0.09\sigma$ CODATA 2018) | **L0** |
| **`nurea_backend`** | 512 × 39 lattice matrix benchmarks (`stdlib` HTTP / NumPy operators) | Degree-8 Chebyshev projection **5.5 ms** (residual RMS **1.089 wt%**, matching $\sqrt{1 - 9/39}\cdot 1.241$); SVD nuclear-norm prox **14 ms**; BIC auto-selector exact on rank-2 & additive matrices | **L0** |
| **`nihiline` + `evolve assay`** | CN121933729A c-BPE-ECL MCF-7 CEA/AFP dual-marker patent curves | Blank-scar audit isolates AFP ng/mL outlier (**592.2 a.u.** vs. **168.0–187.6 a.u.** across the other 3 curves; identical on 2026-12-17); MAP-Elites pulsed drive (~47% off-window) reaches **0.35** (~93% cell viability) vs. **0.00** under continuous-drive fouling | **L0** (scar) / **L2** (kinetic model) |

---

## Documented Negative Results & Falsified Paths (Kept by Design)

To prevent regressions and wasted compute, kgirl explicitly records approaches that failed pre-written bars:
- **Verifier pass $\ne$ correctness**: In earlier swarm rounds and Phase-1 spec runs, **28–36%** of verifier-passing local-7B diffs violated task specs upon human reading (e.g., trie keys colliding on `'#'`, coin-change tie-break bugs). Winners are always scored by reading diffs + `risk_gate`, never by `exit == 0` alone.
- **Local 7B/14B models as diff judges or voters**: Failed to filter subtle spec violations; replaced by deterministic AST/test-count `risk_gate.py`.
- **1.5B model as Jev swarm decider on complex tasks**: Emitted instant `BLOCKED` loops (12× in 11 s); heldout runs use `7b` across roles.
- **Multi-candidate `Builder` pipeline on 7B for spec builds**: Scored **2/20** correct-by-reading on the frozen spec benchmark — tying single-shot 7B (**2/20**) at 13× higher median latency (78.4 s vs. 5.6 s).
- **Offering whole-symbol replacement directly to 7B inside `Mind`**: Caused 7B refusal loops; `kgirl_patch_symbol` is kept strictly as a deterministic MCP tool for frontier callers (**30/30** exact).
- **Unguarded surrogate optimization & unguarded model growth**: Optimizing a single ridge surrogate exploited out-of-distribution extrapolation (+0.135 optimism gap, 8.7 SD outside training support), motivating `evolve fuel`'s support-constrained pessimistic ensemble. Similarly, neural growth without an equal-step control arm credited ordinary extra training steps to architecture resizing, motivating `tauls.session_evolve`'s control-arm morph gate.

---

## What Is Intended Next (Active `L2` Experimental Roadmap)

With exact-power `TEMPER` (`n = 53 / 219 / 527` + 240-item independent-oracle Stage-2 suite), `< 80 °C` `ThermalGuard` clock provenance, `ChaosRNG` vector/kurtosis hardening, `DesktopController`, and the `DaemonServer` $\to$ `Console` live event bridge all verified in-repo at **`L0`**, the remaining open falsification studies are **`L2`** (pipelines and acceptance bars ready, awaiting multi-hour GPU runs):

1. **Desktop-Scale `TA-ULS v2` 2×2 Falsification Study (`L2`)**:
   - Execute `{TA-ULS blocks, plain matched blocks} × {flat, HRM 2×2}` at `small` scale (13M non-embedding parameters) over 0.3B multi-repo tokens across 3 chaos seeds under `ThermalGuard` (`< 80 °C`), judging strictly by validation bits/byte, SM-clock-verified throughput, and `TEMPER` gates.
2. **Stage-2 Specialist Model Swap Trial on the 240-Item Suite (`L2`)**:
   - Evaluate base vs. SFT-distilled quantized GGUF / `MatrixLinear` artifacts across all 240 `kgirl.temper.suite` items at Jev's served temperatures (`0.1, 0.5, 0.9`) plus unscored shadow traffic (`G0–G4`).
3. **Phase 3 Adaptive Runtime Routing (`L2`)**:
   - Tiered complexity routing across local `1.5b` / `7b` / `TA-ULS` backends and KV-cache-pinned system prompts on 8 GB VRAM with pre-registered latency and accuracy bars.
