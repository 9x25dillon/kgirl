# kgirl — System Architecture (top-down)

**Version:** 2026.12.24+dual.1 · **Branch:** feat/dual-mind · **License:** Apache-2.0 (third-party files: see THIRD_PARTY.md)

kgirl is a local-first autonomous coding agent and model-engineering platform. The dual-mind
release couples two models into one supervised, evidence-gated learning system that runs
entirely on a single workstation (RTX 2080 SUPER 8 GB, i9-9900K, 62 GB RAM):

- **Mind A — the evolving learner.** A kgirl-native TA-ULS language model lineage that
  continuously learns from verified session data through a closed, monotone-gated loop:
  SFT → HoloMemory distillation → capacity morphing → per-matrix quantization → atomic
  generation promotion → hot-reload serving. A separately trained 43.7M-parameter
  `tauls_qwen4` mesh (v1-mesh-s) is hash-pinned and served as a specialist via council_v2.
  A LoRA coder lane evolves adapters on Qwen2.5-Coder-1.5B under the same evidence discipline.
- **Mind B — the agentic recursive harness.** The existing agent machinery (Mind conversation
  loop, Jev verified swarms, System-1 intuition, HELIX self-review, Atlas index, Soup memory,
  Hermes routing) plus a supervised autopilot that drives Mind A's evolution nightly and
  gates every promotion: TEMPER G0–G4 paired evidence, a Qwen4-35B-A3B judge verdict, a
  zero-leak screen, and a fail-closed conjunction. Red or incomplete evidence ⇒ atomic rollback.

## 1. Layer map

```
┌────────────────────────────────────────────────────────────────────────────┐
│ L7  Interfaces        CLI (kgirl, kgirl-dual) · MCP server · console/studio  │
│                       systemd user units (nightly autopilot timer)         │
├────────────────────────────────────────────────────────────────────────────┤
│ L6  Orchestration     kgirl.dual: autopilot · channel · wiring · judge       │
│                       adapter_bank · coder_server · mesh_bridge · mind_a   │
├────────────────────────────────────────────────────────────────────────────┤
│ L5  Agent harness     mind (reflect/curate/evolve) · jev (swarm/intuition)   │
│                       helix (review-as-code) · hermes (role routing)         │
├────────────────────────────────────────────────────────────────────────────┤
│ L4  Model backends    ollama_backend · tauls_backend · openai_backend        │
│                       anthropic_backend (opt-in cloud) · weights registry  │
├────────────────────────────────────────────────────────────────────────────┤
│ L3  Learning engine   tauls (TA-ULS model/train/distill/morph/quant/         │
│                       session_evolve/weight_bank) · temper (evidence gates)│
│                       vessel (MatrixDB identity) · holo (HoloMemory)       │
├────────────────────────────────────────────────────────────────────────────┤
│ L2  Safety & evidence ecse (GenesisDial/CommitGate) · eos_moe (sealed prime  │
│                       store) · guild (certification) · efl (verification)  │
├────────────────────────────────────────────────────────────────────────────┤
│ L1  Storage           Atlas (code index) · Soup (memory) · MatrixDB (hash-   │
│                       chained ledgers) · SQLite/WAL · token shards (mmap)  │
├────────────────────────────────────────────────────────────────────────────┤
│ L0  Host              Ollama :11434 · llama.cpp Vulkan (judge :8092, coder   │
│                       :8093) · council_v2 :8091 · CUDA torch · ChaosRNG      │
└────────────────────────────────────────────────────────────────────────────┘
```

## 2. Dual-mind data flow

```
verified trajectories ──► channel.collect ──► leak screen (TEMPER shingles, fail closed)
(harness SFT exports,            │                      │
 judge-re-verified drills,       ▼                      ▼
 chat auto-export copy)    session_sft.jsonl      MindA.evolve (session_evolve)
                                                  SFT→distill→morph→quant→promote
                                                        │
                              ┌─────────────────────────┤
                              ▼                         ▼
                    TEMPER run_suite             previous generation
                    (tuned arm, 240 items)       (base arm, paired)
                              └────────┬────────────────┘
                                       ▼
                          gate.evaluate G0–G4 + shadow decisions
                                       ▼
                          Qwen4 judge verdict (on-demand :8092)
                                       ▼
                    fail-closed conjunction (ACCEPT ∧ ACCEPT ∧ clean)
                              ▼                    ▼
                        keep generation      MindA.rollback (atomic symlink)
                              └────────┬───────────┘
                                       ▼
                          hash-chained ledger (MatrixDB)
```

A→B inference: TAULSBackend specialist (opt-in jev wiring; temper `tauls-jev` tiered path).
LoRA lane: adapter_bank stages verified overlays on the sealed base vessel; coder_server
hotswaps via `/lora-adapters` inside `drain_and_swap`; reversal = scale zero; rollback
reapplies backend state.

## 3. Subsystem directory (src/kgirl/)

| Package | Responsibility |
|---|---|
| `dual/` | Dual-mind orchestration: config, ledger, vram, mind_a, mesh_bridge, judge, wiring, adapter_bank, coder_server, lora_train, channel, autopilot, CLI |
| `harness/` | Agent service: daemon, MCP, console, mind, jev, helix, hermes, llm backends, atlas, soup |
| `tauls/` | TA-ULS model, trainer, tokenizer, data, distill/improve, morph, weight_bank, session_evolve, thermal, chaos, LGD-LR |
| `temper/` | Stage-2 suite, paired runs, G0–G4 gate, leak screen |
| `vessel/` | MatrixDB hash-chained identity/ledger, CKA geometry, invariance, autopilot |
| `ecse/` | GenesisDial presets, CommitGate, aegis invariants, fault injection, evolve loop |
| `eos_moe/` | Sealed prime-CRT weight store, retrieval router, certification gates |
| `efl/` | Energy/fractal verification, coherence, research trajectory registry |
| `evolve/` | ChaosRNG, MAP-Elites, fuel/evolution experiments |
| `guild/`, `iwme/`, `life/`, `resonance/`, `cognitive/`, `neutronics/`, `nihiline/` | Research lanes (certification, attention, RL vitals, resonance, legacy cognition) |
| `flash1214/` | Vessel registry hotswap discipline (core weights absent — HOLD) |
| `fboy/` | Mixture-addressed basin architecture + SoBinLex governance + local runtime |
| `studio/`, `suite_status/` | Packaging UI server, suite status reporting |

## 4. Runtime layout (outside the repo)

| Path | Contents |
|---|---|
| `~/.kgirl/` | Live daemon home: agent.sock, journal.db, atlas/soup/helix/conversations DBs, life.json |
| `~/.kgirl/dual/` | Dual state: config.json, ledger.db, mind_a/{mesh,lifecycle}, adapters/{gguf,smoke-v1,registry}, channel/, data/, judge/, coder/ |
| `~/.kgirl/dual/models/Qwen2.5-Coder-1.5B/` | HF base weights (Apache-2.0, 3.09 GB safetensors) |
| `~/Qwen4/` | Qwen4-35B-A3B GGUF shards (36 GB) + MTP draft, llama.cpp Vulkan build, council_v2, tauls_qwen4, qlora venv, runs/tauls_qwen4_mesh (pinned source) |
| `~/work/kgirl-*` | ~54 topic worktrees of 9x25dillon/kgirl |
| `~/kgirl-teach/`, `~/coding-interview-university/kgirl/` | Drill experiments; CIU curriculum integration |

## 5. Engineering discipline

- **Evidence-gated promotion:** no weight change becomes active without measured evidence;
  every decision is hash-chained and independently verifiable (`DualLedger.verify`).
- **Immutable bases:** SHA-256 pinned before/after training and inference; overlays bound to
  verified parent fingerprints; atomic symlink promotion with drain/rollback.
- **Deterministic chaos:** all randomness from logistic-map ChaosRNG/Sampler streams; no
  `random`/`np.random` in platform code.
- **Local-only default:** `KGIRL_LOCAL_ONLY=1`; cloud backends strictly opt-in; privacy guard
  tests whitelist every network-touching module and enforce loopback-only hosts.
- **Fail-closed gates:** NaN evaluations quarantine; leak screens abort; incomplete evidence
  never promotes; rollback is automatic and audited.
- **Tests:** 13+ offline suites in CI (harness 1086, dual 62, tauls 54, temper 34, fboy 20, …);
  fault-injection suites for hotswap and gates; pre-registered recipes for real-model training.

## 6. Complete folder tree (all files, .git excluded)

Generated from the feat/dual-mind worktree at packaging time; runtime-state and external
weight inventories follow the repo tree.
```text
kgirl/  (feat/dual-mind worktree)
├── .claude/
│   ├── agents/
│   │   └── temper.md
│   ├── hooks/
│   │   └── temper_guard.py
│   └── skills/
│       ├── evolve-designs/
│       │   └── SKILL.md
│       ├── kgirl-blast-radius/
│       │   └── SKILL.md
│       ├── mcp-builder-hardened/
│       │   ├── reference/
│       │   │   ├── blast_radius_review.md
│       │   │   ├── evaluation.md
│       │   │   ├── mcp_best_practices.md
│       │   │   ├── node_mcp_server.md
│       │   │   └── python_mcp_server.md
│       │   ├── scripts/
│       │   │   ├── blast_radius_check.py
│       │   │   ├── connections.py
│       │   │   ├── evaluation.py
│       │   │   ├── example_evaluation.xml
│       │   │   ├── requirements.txt
│       │   │   └── test_blast_radius_check.py
│       │   ├── LICENSE.txt
│       │   ├── NOTICE.md
│       │   └── SKILL.md
│       └── nihiline-assay/
│           └── SKILL.md
├── .github/
│   └── workflows/
│       ├── publish.yml
│       ├── stale.yml
│       └── tests.yml
├── advanced_embedding_pipeline/
│   ├── __init__.py
│   ├── demo.py
│   ├── fractal_cascade_embedder.py
│   ├── hybrid_pipeline.py
│   ├── INTEGRATION_SUMMARY.md
│   ├── integration_test.py
│   ├── mathematical_embedder.py
│   ├── optimizer.py
│   ├── README.md
│   ├── requirements.txt
│   ├── semantic_embedder.py
│   ├── setup.py
│   └── simple_test.py
├── configs/
│   ├── config_16B.json
│   ├── config_236B.json
│   ├── config_671B.json
│   ├── config_lfm2.json
│   ├── config_v3.1.json
│   ├── docker-compose.yml
│   ├── portable.yml
│   ├── Project.toml
│   ├── pyvenv.cfg
│   ├── requirements-dev.txt
│   ├── requirements-extra.txt
│   └── requirements.txt
├── context-relay/
│   ├── .claude-plugin/
│   │   └── marketplace.json
│   ├── docs/
│   │   ├── BLAST_RADIUS.md
│   │   ├── DECISIONS.md
│   │   ├── KGIRL_HARNESS.md
│   │   ├── PLATFORM_NOTES_ADDENDUM.md
│   │   └── WORKFLOWS.md
│   ├── model/
│   │   └── relay-model.json
│   ├── plugins/
│   │   └── porter-blast-radius/
│   │       ├── .claude-plugin/
│   │       │   └── plugin.json
│   │       ├── examples/
│   │       │   ├── kgirl-harness.model.json
│   │       │   ├── porter-workspace.model.json
│   │       │   └── porter.json
│   │       ├── lib/
│   │       │   ├── atlas.mjs
│   │       │   ├── discover.mjs
│   │       │   ├── engine.mjs
│   │       │   └── fsguard.mjs
│   │       ├── model/
│   │       │   └── connector.model.json
│   │       ├── server/
│   │       │   ├── index.mjs
│   │       │   └── tools.mjs
│   │       ├── skills/
│   │       │   └── blast-radius/
│   │       │       └── SKILL.md
│   │       ├── test/
│   │       │   ├── atlas-schema.sql
│   │       │   ├── atlas.test.mjs
│   │       │   ├── connector-model.test.mjs
│   │       │   ├── connector.test.mjs
│   │       │   ├── fixtures.mjs
│   │       │   ├── hygiene.test.mjs
│   │       │   ├── kgirl-model.test.mjs
│   │       │   ├── merge.test.mjs
│   │       │   └── server.test.mjs
│   │       ├── .mcp.json
│   │       └── README.md
│   ├── skills/
│   │   └── mcp-builder-hardened/
│   │       ├── reference/
│   │       │   ├── blast_radius_review.md
│   │       │   ├── evaluation.md
│   │       │   ├── mcp_best_practices.md
│   │       │   ├── node_mcp_server.md
│   │       │   └── python_mcp_server.md
│   │       ├── scripts/
│   │       │   ├── blast_radius_check.py
│   │       │   ├── connections.py
│   │       │   ├── evaluation.py
│   │       │   ├── example_evaluation.xml
│   │       │   ├── requirements.txt
│   │       │   └── test_blast_radius_check.py
│   │       ├── LICENSE.txt
│   │       ├── NOTICE.md
│   │       └── SKILL.md
│   ├── tools/
│   │   ├── relay-model.mjs
│   │   ├── relay-model.test.mjs
│   │   ├── sync-subtree.sh
│   │   └── sync-subtree.test.mjs
│   └── README.md
├── data/
│   ├── 22e94c54cbf7934afd684754b7b84513f04f1d
│   ├── 9x25dillon_LiMp_ luck
│   ├── bc-c5221a6f-1fa6-4e1d-9227-515f76569ff6-e270
│   ├── benchmark_full_stack_results.json
│   ├── benchmark_results.json
│   ├── carryon.db
│   ├── carryon.zip
│   ├── chaos_rag_single2.zip
│   ├── CodeChunks.db
│   ├── demo_results.json
│   ├── integration_map.json
│   ├── limp_module_status.json
│   ├── suo
│   └── yhwh_soliton_evolution.png
├── docs/
│   ├── api/
│   │   └── API.md
│   ├── archive/
│   │   └── sydv_appended_bundle.txt
│   ├── branch-review/
│   │   └── ARCHIVED_BRANCHES_2026-12-05.md
│   ├── cognitive/
│   │   └── coupled_manifolds.md
│   ├── dual/
│   │   ├── BASELINE.md
│   │   └── README.md
│   ├── efl/
│   │   ├── EFL_v2_Rewritten.tex
│   │   └── README.md
│   ├── eos_moe/
│   │   └── README.md
│   ├── evolve/
│   │   ├── figures/
│   │   │   └── assay_run.png
│   │   └── README.md
│   ├── fboy/
│   │   ├── evidence/
│   │   │   ├── fboy_torch_council_report.json
│   │   │   ├── fboy_torch_council_report.sha256
│   │   │   ├── fboy_torch_followup_report.json
│   │   │   └── fboy_torch_followup_report.sha256
│   │   ├── FBOY_REAL_PLAN.md
│   │   ├── FBOY_REPORT.md
│   │   ├── LOCAL_SMOOTH_STACK.md
│   │   ├── OPERATOR_SPEC.md
│   │   ├── README.md
│   │   └── SOBINLEX_INTEGRATION.md
│   ├── flash1214/
│   │   ├── audit_evidence/
│   │   │   ├── existing/
│   │   │   │   └── report.json
│   │   │   ├── hashes/
│   │   │   │   └── report.json
│   │   │   ├── regressions/
│   │   │   │   └── report.json
│   │   │   ├── regressions-after-fix/
│   │   │   │   └── report.json
│   │   │   ├── seal/
│   │   │   │   └── report.json
│   │   │   └── commands.json
│   │   ├── working_form/
│   │   │   ├── artifacts/
│   │   │   │   ├── chat_template.jinja
│   │   │   │   ├── dspark_lora_delta.npz
│   │   │   │   ├── probe_manifest.json
│   │   │   │   └── tokenizer_meta.json
│   │   │   ├── registry_snapshot/
│   │   │   │   ├── active/
│   │   │   │   │   └── manifest.json
│   │   │   │   ├── vessels/
│   │   │   │   │   ├── ce13d7d9f17075c2c40c21a1563cb9ade9fc2ce5a6bbfcba0a26e9829b428c77/
│   │   │   │   │   │   └── manifest.json
│   │   │   │   │   ├── d61dde7ecb3917218c885eefba564fd3f533dcc9f76d12243ba744530f9644ff/
│   │   │   │   │   │   └── manifest.json
│   │   │   │   │   └── e73997d1321fe73501fcae71f370cdf6affdaa2015510d2ae20bda0decdcb49d/
│   │   │   │   │       └── manifest.json
│   │   │   │   └── registry.db
│   │   │   ├── completion.json
│   │   │   ├── README.md
│   │   │   └── SHA256SUMS
│   │   ├── omen_hardware_profile.json
│   │   ├── PHASE10_NEXUS_STUDIO_INTEGRATION.md
│   │   ├── provisioning_request.json
│   │   ├── README.md
│   │   └── SECOND_ENGINEER_AUDIT.md
│   ├── guides/
│   │   ├── how i setup local/
│   │   │   └── kskul.txt
│   │   ├── COMPLETE_SETUP_AND_EXECUTION_GUIDE.md
│   │   ├── COMPLETE_STARTUP_GUIDE.md
│   │   ├── DEPLOYMENT_INSTRUCTIONS.md
│   │   ├── FULL_SYSTEM_STARTUP.md
│   │   ├── HF_UPLOAD_GUIDE.md
│   │   ├── LOCAL_LLM_SETUP.md
│   │   ├── OLLAMA_USAGE_EXAMPLES.md
│   │   ├── QUICK_OLLAMA_SETUP.md
│   │   ├── QUICK_REFERENCE.md
│   │   ├── QUICKSTART.md
│   │   ├── RUN_COMPLETE_SYSTEM.md
│   │   ├── SERVICE_STARTUP_GUIDE.md
│   │   ├── START_CHECKLIST.txt
│   │   └── START_EVERYTHING.md
│   ├── guild/
│   │   ├── evidence/
│   │   │   └── m0/
│   │   │       ├── a1-headroom.manifest.json
│   │   │       └── rng-check.manifest.json
│   │   ├── DECISIONS.md
│   │   ├── DESIGN.md
│   │   ├── NEGATIVE_RESULTS.md
│   │   ├── PREREGISTRATION.md
│   │   └── README.md
│   ├── handoff/
│   │   ├── HANDOFF-2026-10-19-claude-opus.md
│   │   ├── HANDOFF-2026-11-13-claude-opus.md
│   │   └── HANDOFF-2026-11-16-fable.md
│   ├── harness/
│   │   ├── AGENT_SERVICE.md
│   │   ├── ATLAS_REPORT.md
│   │   ├── CONSOLE.md
│   │   ├── HELIX.md
│   │   ├── HOLO.md
│   │   ├── MIND-RULES.md
│   │   ├── MIND.md
│   │   ├── NEXUS.md
│   │   ├── PORTER.md
│   │   ├── READ_AUDIT.md
│   │   ├── README.md
│   │   ├── SMOKE.md
│   │   ├── UI.md
│   │   └── UI_UPGRADE_EXECUTION_PLAN.md
│   ├── integration/
│   │   ├── AIPYAPP_DISCOVERY.md
│   │   ├── AIPYAPP_INTEGRATION_COMPLETE.md
│   │   ├── AIPYAPP_INTEGRATION_PLAN.md
│   │   ├── ALL_COMPONENTS_INTEGRATED.md
│   │   ├── ALULS_QWEN_INTEGRATION.md
│   │   ├── COCO_INTEGRATION.md
│   │   ├── COMPLETE_INTEGRATION_SUMMARY.md
│   │   ├── COMPREHENSIVE_INTEGRATION_MAP.md
│   │   ├── DEEP_INTEGRATION_GUIDE.md
│   │   ├── INDEX_ALL_INTEGRATIONS.md
│   │   ├── INTEGRATION_COMPLETE.md
│   │   ├── INTEGRATION_DEPENDENCY_MAP.md
│   │   ├── INTEGRATION_SUMMARY.md
│   │   ├── LOOM_INTEGRATION.md
│   │   ├── MASTER_INTEGRATION_SUMMARY.md
│   │   ├── README_COMPLETE_INTEGRATION.md
│   │   ├── README_INTEGRATION.md
│   │   ├── UNIFIED_COHERENCE_INTEGRATION.md
│   │   ├── YHWH_ABCR_INTEGRATION_SUMMARY.md
│   │   ├── YHWH_QUICKSTART.md
│   │   └── YHWH_SOLITON_INTEGRATION_GUIDE.md
│   ├── iwme/
│   │   └── README.md
│   ├── life/
│   │   └── README.md
│   ├── neutronics/
│   │   └── README.md
│   ├── nihiline/
│   │   ├── figures/
│   │   │   ├── array.png
│   │   │   ├── bloom.png
│   │   │   ├── calibration.png
│   │   │   ├── gap.png
│   │   │   └── pulse.png
│   │   └── README.md
│   ├── nurea/
│   │   └── README.md
│   ├── resonance/
│   │   └── README.md
│   ├── tauls/
│   │   ├── LIFECYCLE.md
│   │   └── README.md
│   ├── technical/
│   │   ├── ALL_CREATED_FILES.txt
│   │   ├── ALL_FILES_FOR_HUGGINGFACE.txt
│   │   ├── Ami.md
│   │   ├── BENCHMARK_ANALYSIS.md
│   │   ├── CHAOS_RAG_JULIA.md
│   │   ├── china.md
│   │   ├── COGNITIVE_COMMUNICATION_ORGANISM_PROGRESS.md
│   │   ├── COMMANDS_IN_ORDER.txt
│   │   ├── COMPILATION_INSTRUCTIONS.md
│   │   ├── COMPLETE_ACHIEVEMENT_REPORT.md
│   │   ├── COMPLETE_SYSTEM_GUIDE.md
│   │   ├── COMPLETE_SYSTEM_READY.md
│   │   ├── COMPLETE_UNIFIED_SYSTEM.md
│   │   ├── COMPREHENSIVE_TECHNICAL_REPORT.md
│   │   ├── CONTRIBUTING.md
│   │   ├── CRD_Graphics_and_Social.md
│   │   ├── CRD_Plain_Language_Summary.md
│   │   ├── DEEP_REPOSITORY_REVIEW.md
│   │   ├── docs_integration.md
│   │   ├── EASY_FILE_ACCESS.md
│   │   ├── EVERYTHING_READY.md
│   │   ├── EXECUTIVE_SUMMARY.md
│   │   ├── feature_request.md
│   │   ├── feet.md
│   │   ├── FINAL_COMPLETE_SUMMARY.md
│   │   ├── FINAL_IMPLEMENTATION_SUMMARY.md
│   │   ├── FINAL_PROJECT_SUMMARY.md
│   │   ├── FINAL_VISUAL_SUMMARY.txt
│   │   ├── FUNCTION_DISPLAY_GUIDE.md
│   │   ├── INTEGRATION_SUMMARY.txt
│   │   ├── luimennua.md
│   │   ├── MARKET_COMPARISON.md
│   │   ├── MASTER_DOCUMENTATION_INDEX.md
│   │   ├── MASTER_INDEX_ALL_FILES.md
│   │   ├── mathface.md
│   │   ├── NEWTHOUGHT_README.md
│   │   ├── QUANTUM_KNOWLEDGE_README.md
│   │   ├── QUANTUM_LIMPS_INTEGRATION_README.md
│   │   ├── README_PUBLICATION_PACKAGE.md
│   │   ├── README_TAU_ULS_WaveCaster.md
│   │   ├── RECURSIVE_COGNITION_GUIDE.md
│   │   ├── RESEARCH_FINDINGS.md
│   │   ├── SECURITY.md
│   │   ├── SECURITY_UPDATES.md
│   │   ├── SESSION_SUMMARY.md
│   │   ├── SYSTEM_OVERVIEW.md
│   │   ├── THE_BLOOM_IS_COMPLETE.md
│   │   ├── THZ_WEARABLE_HARDWARE_SPEC.md
│   │   ├── twoti.. md
│   │   ├── ULTIMATE_ACHIEVEMENT_SUMMARY.md
│   │   ├── ULTIMATE_INTEGRATION_COMPLETE.md
│   │   ├── UNIFIED_SYSTEM_README.md
│   │   ├── UNLOCK_64GB_PERFORMANCE.md
│   │   ├── untitled.txt
│   │   ├── WHAT_IS_HAPPENING.md
│   │   └── WHAT_YOU_CREATED.md
│   ├── temper/
│   │   └── README.md
│   ├── vessel/
│   │   ├── AUTOPILOT.md
│   │   └── README.md
│   └── PRIVACY.md
├── examples/
│   ├── ask_client.py
│   ├── chaos_rag_client.py
│   ├── README.md
│   └── rerank_client.py
├── frontend/
│   ├── App.tsx
│   ├── Backup.tsx
│   ├── ConsentPrivacy.tsx
│   ├── Dashboard.tsx
│   ├── Detail.tsx
│   ├── ImportSources.tsx
│   ├── List.tsx
│   ├── PersonaBasics.tsx
│   ├── PrimerPreview.tsx
│   ├── ReviewPin.tsx
│   ├── Start.tsx
│   ├── Studio.tsx
│   └── Timeline.tsx
├── legacy/
│   ├── recovered/
│   │   ├── pre-reorg-2025/
│   │   │   ├── advanced_embedding_pipeline/
│   │   │   │   ├── hybrid_pipeline.py
│   │   │   │   └── mathematical_embedder.py
│   │   │   ├── src/
│   │   │   │   └── chaos_llm/
│   │   │   │       └── services/
│   │   │   │           ├── matrix_processor.py
│   │   │   │           ├── motif_engine.py
│   │   │   │           └── suggestions.py
│   │   │   ├── tests/
│   │   │   │   ├── smoke_adapters.py
│   │   │   │   ├── test_llm_orchestrator.py
│   │   │   │   └── test_tauls_evaluator.py
│   │   │   └── README.md
│   │   └── MANIFEST.json
│   ├── root/
│   │   ├── (QNPCE) v3.0.py
│   │   ├── .01📎📎 __init__.py
│   │   ├── adapter_integration_demo.py
│   │   ├── advanced_cognitive_enhancements.py
│   │   ├── aipyapp_playground.py
│   │   ├── aluls_numbskull_adapter.py
│   │   ├── AOv6.py
│   │   ├── API.md
│   │   ├── api.py
│   │   ├── AqmpU.py
│   │   ├── Auric Octitrice 7.py
│   │   ├── Auric-octitrice QEP.py
│   │   ├── Auric.py
│   │   ├── autonomous_learning_orchestrator.py
│   │   ├── benchmark_full_stack.py
│   │   ├── benchmark_integration.py
│   │   ├── bi-inrefernce.py
│   │   ├── bloom_backend.py
│   │   ├── Bloop.py
│   │   ├── Bogile.py
│   │   ├── Bothrealdata.py
│   │   ├── bridge_newthought_crd.py
│   │   ├── chaos_llm_integration.py
│   │   ├── CoCo_0rg.py
│   │   ├── coco_integrated_playground.py
│   │   ├── code_self_improvement.py
│   │   ├── cognitive_communication_organism.py
│   │   ├── cognitive_integration_bridge.py
│   │   ├── cognitive_organism_numbskull_adapter.py
│   │   ├── complete_adapter_suite_demo.py
│   │   ├── complete_integration_orchestrator.py
│   │   ├── complete_integration_runner.py
│   │   ├── complete_system_integration.py
│   │   ├── complete_unified_platform.py
│   │   ├── continue_training.py
│   │   ├── crd.py
│   │   ├── Creative.py
│   │   ├── demo.py
│   │   ├── demo_adapter.py
│   │   ├── demo_basic.py
│   │   ├── demo_consensus.py
│   │   ├── demo_emergent_system.py
│   │   ├── demo_integrated_system.py
│   │   ├── dianne_polyserve.py
│   │   ├── domain_mapping.py
│   │   ├── dual_llm_orchestrator.py
│   │   ├── emergent_cognitive_network.py
│   │   ├── emergent_network_numbskull_adapter.py
│   │   ├── enable_aluls_and_qwen.py
│   │   ├── enhanced_display_playground.py
│   │   ├── enhanced_graph_store.py
│   │   ├── enhanced_vector_index.py
│   │   ├── enhanced_wavecaster.py
│   │   ├── evaluate_model.py
│   │   ├── evolutionary_communicator.py
│   │   ├── evolutionary_numbskull_adapter.py
│   │   ├── fp8_cast_bf16.py
│   │   ├── full_system_demo.py
│   │   ├── generate.py
│   │   ├── holographic_memory_system.py
│   │   ├── ingest_raw_data.py
│   │   ├── ingest_repository_code.py
│   │   ├── integrated_api_server.py
│   │   ├── integrated_wavecaster_runner.py
│   │   ├── integration_health_check.py
│   │   ├── interact_with_kgirl.py
│   │   ├── kgirl_api_server.py
│   │   ├── kgirl_inference.py
│   │   ├── limp_module_manager.py
│   │   ├── limps_eopiez_adapter.py
│   │   ├── limps_holographic_orchestrator.py
│   │   ├── llm_adapters.py
│   │   ├── llm_eval.py
│   │   ├── llm_orchestrator.py
│   │   ├── llm_training_adapter.py
│   │   ├── loom_bridge.py
│   │   ├── main.py
│   │   ├── master_data_flow_orchestrator.py
│   │   ├── master_playground.py
│   │   ├── matrix_processor.py
│   │   ├── memories.py
│   │   ├── model.py
│   │   ├── motif_engine.py
│   │   ├── narrative_numbskull_adapter.py
│   │   ├── neuro_symbolic_engine.py
│   │   ├── neuro_symbolic_numbskull_adapter.py
│   │   ├── numbskull_dual_orchestrator.py
│   │   ├── play
│   │   ├── play.py
│   │   ├── play_aluls_qwen.py
│   │   ├── playground.py
│   │   ├── prime.py
│   │   ├── pytorch_components_numbskull_adapter.py
│   │   ├── QBCROM.py
│   │   ├── qgi.py
│   │   ├── qrnsx.py
│   │   ├── quantum_holographic_knowledge_synthesis.py
│   │   ├── quantum_hyperspatial_resonance_v5.py
│   │   ├── quantum_knowledge_database.py
│   │   ├── quantum_knowledge_demo.py
│   │   ├── quantum_knowledge_processing.py
│   │   ├── quantum_limps_demo.py
│   │   ├── quantum_limps_integration.py
│   │   ├── quantum_llm_interface.py
│   │   ├── quick_demo.py
│   │   ├── ranker.py
│   │   ├── Real data.py
│   │   ├── recursive_ai_core.py
│   │   ├── recursive_ai_system.py
│   │   ├── recursive_cognitive_knowledge.py
│   │   ├── recursive_cognitive_system.py
│   │   ├── recursive_playground.py
│   │   ├── reorganize_kgirl.py
│   │   ├── research_simulation.py
│   │   ├── resonant_vector_sanctuary.py
│   │   ├── resonant_vector_sanctuary_v2.py
│   │   ├── retrain_model.py
│   │   ├── retrain_with_fractals.py
│   │   ├── run_demo.py
│   │   ├── run_integrated_workflow.py
│   │   ├── Safety_agent.py
│   │   ├── self_improving_system.py
│   │   ├── Server.jl
│   │   ├── server.jl
│   │   ├── setup_limps_service.jl
│   │   ├── Sfpud.py
│   │   ├── signal_processing_numbskull_adapter.py
│   │   ├── simple_integrated_wavecaster_demo.py
│   │   ├── soulpacks.py
│   │   ├── suggestions.py
│   │   ├── sydv.py
│   │   ├── tauls_model.py
│   │   ├── test_consciousness_system.py
│   │   ├── test_emergent_system.py
│   │   ├── test_enhanced_system.py
│   │   ├── test_newthought.py
│   │   ├── test_newthought_standalone.py
│   │   ├── test_system.py
│   │   ├── thz_coherence_wearable_spec.py
│   │   ├── train_cpu_optimized.py
│   │   ├── train_neurosymbiotic.py
│   │   ├── train_smart.py
│   │   ├── train_tauls.py
│   │   ├── UCs.py
│   │   ├── unified_cognitive_orchestrator.py
│   │   ├── unified_quantum_llm_system.py
│   │   ├── update_imports.py
│   │   ├── verify_all_components.py
│   │   ├── verify_integration.py
│   │   ├── web_dashboard.py
│   │   ├── yhwh_abcr_integration.py
│   │   └── yhwh_demo_interactive.py
│   ├── scripts/
│   │   ├── demo/
│   │   │   ├── benchmark_full_stack.py
│   │   │   ├── benchmark_integration.py
│   │   │   ├── demo.py
│   │   │   ├── demo_adapter.py
│   │   │   ├── demo_basic.py
│   │   │   ├── demo_consensus.py
│   │   │   ├── demo_emergent_system.py
│   │   │   ├── demo_integrated_system.py
│   │   │   ├── full_system_demo.py
│   │   │   ├── master_playground.py
│   │   │   ├── playground.py
│   │   │   ├── quick_demo.py
│   │   │   ├── run_demo.py
│   │   │   ├── simple_integrated_wavecaster_demo.py
│   │   │   ├── test_emergent_system.py
│   │   │   ├── test_enhanced_system.py
│   │   │   ├── test_local_llm.py
│   │   │   ├── test_newthought.py
│   │   │   ├── test_newthought_standalone.py
│   │   │   ├── test_system.py
│   │   │   ├── verify_all_components.py
│   │   │   └── verify_integration.py
│   │   └── workflows/
│   │       ├── adapter_integration_demo.py
│   │       ├── complete_adapter_suite_demo.py
│   │       ├── complete_integration_orchestrator.py
│   │       ├── complete_integration_runner.py
│   │       ├── complete_system_integration.py
│   │       ├── complete_unified_platform.py
│   │       ├── generate.py
│   │       ├── generate_graphical_abstract.py
│   │       ├── integrated_wavecaster_runner.py
│   │       ├── integration_health_check.py
│   │       ├── master_data_flow_orchestrator.py
│   │       ├── research_simulation.py
│   │       ├── run_integrated_workflow.py
│   │       └── upload_to_hf.py
│   ├── src/
│   │   ├── chaos_llm/
│   │   │   ├── services/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── al_uls.py
│   │   │   │   ├── al_uls_client.py
│   │   │   │   ├── al_uls_ws_client.py
│   │   │   │   ├── coherence_bridge.py
│   │   │   │   ├── entropy_engine.py
│   │   │   │   ├── matrix_processor.py
│   │   │   │   ├── motif_engine.py
│   │   │   │   ├── newthought.py
│   │   │   │   ├── numbskull.py
│   │   │   │   ├── qgi.py
│   │   │   │   ├── retrieval.py
│   │   │   │   ├── suggestions.py
│   │   │   │   ├── unified_coherence_recovery.py
│   │   │   │   └── unitary_mixer.py
│   │   │   ├── __init__.py
│   │   │   └── api.py
│   │   └── kgirl/
│   │       ├── api/
│   │       │   ├── __init__.py
│   │       │   ├── api.py
│   │       │   ├── bloom_backend.py
│   │       │   └── integrated_api_server.py
│   │       ├── cognitive/
│   │       │   ├── __init__.py
│   │       │   ├── advanced_cognitive_enhancements.py
│   │       │   ├── CoCo_0rg.py
│   │       │   ├── cognitive_communication_organism.py
│   │       │   ├── cognitive_integration_bridge.py
│   │       │   ├── cognitive_organism_numbskull_adapter.py
│   │       │   ├── coupled_manifolds.py
│   │       │   ├── emergent_cognitive_network.py
│   │       │   ├── emergent_cognitive_system.py
│   │       │   ├── emergent_network_numbskull_adapter.py
│   │       │   ├── emergent_visualizer.py
│   │       │   ├── evolutionary_communicator.py
│   │       │   ├── holographic_pipeline_adapter.py
│   │       │   ├── narrative_agent.py
│   │       │   ├── neuro_symbolic_engine.py
│   │       │   ├── neuro_symbolic_numbskull_adapter.py
│   │       │   ├── neurosymbiotic_coherence_training.py
│   │       │   ├── NEWTHOUGHT_WORKFLOW_ALGORITHM.py
│   │       │   ├── nonlocal_consciousness.py
│   │       │   ├── recursive_ai_core.py
│   │       │   ├── recursive_ai_system.py
│   │       │   ├── recursive_cognitive_knowledge.py
│   │       │   ├── recursive_cognitive_system.py
│   │       │   ├── recursive_playground.py
│   │       │   └── unified_cognitive_orchestrator.py
│   │       ├── core/
│   │       │   ├── __init__.py
│   │       │   ├── ASPM_system.py
│   │       │   ├── Bloop.py
│   │       │   ├── bridge_newthought_crd.py
│   │       │   ├── Brio.py
│   │       │   ├── chaos_llm_integration.py
│   │       │   ├── distributed_knowledge_base.py
│   │       │   ├── entropy_engine.py
│   │       │   ├── infractence.py
│   │       │   ├── INST.py
│   │       │   ├── kernel.py
│   │       │   ├── limp_module_manager.py
│   │       │   ├── limps_eopiez_adapter.py
│   │       │   ├── limps_holographic_orchestrator.py
│   │       │   ├── logic_plague.py
│   │       │   ├── loom_bridge.py
│   │       │   ├── matrix_processor.py
│   │       │   ├── matrix_processor_adapter.py
│   │       │   ├── model.py
│   │       │   ├── motif_engine.py
│   │       │   ├── No done.py
│   │       │   ├── QABCr.py
│   │       │   ├── Sfpud.py
│   │       │   ├── signal_processing.py
│   │       │   ├── sydv.py
│   │       │   ├── Theeree.py
│   │       │   ├── UCs.py
│   │       │   └── yyybet.py
│   │       ├── embeddings/
│   │       │   ├── __init__.py
│   │       │   ├── fractal_resonance.py
│   │       │   └── unifiedcoherenceengine.py
│   │       ├── llm/
│   │       │   ├── __init__.py
│   │       │   ├── aipyapp_playground.py
│   │       │   ├── al_uls.py
│   │       │   ├── al_uls_client.py
│   │       │   ├── al_uls_ws_client.py
│   │       │   ├── aluls_numbskull_adapter.py
│   │       │   ├── coco_integrated_playground.py
│   │       │   ├── dual_llm_orchestrator.py
│   │       │   ├── enable_aluls_and_qwen.py
│   │       │   ├── evolutionary_numbskull_adapter.py
│   │       │   ├── limp_numbskull_integration_map.py
│   │       │   ├── llm_adapters.py
│   │       │   ├── llm_eval.py
│   │       │   ├── llm_orchestrator.py
│   │       │   ├── llm_training_adapter.py
│   │       │   ├── narrative_numbskull_adapter.py
│   │       │   ├── newthought_hf_integration.py
│   │       │   ├── numbskull_dual_orchestrator.py
│   │       │   ├── play_aluls_qwen.py
│   │       │   ├── pytorch_components_numbskull_adapter.py
│   │       │   ├── signal_processing_numbskull_adapter.py
│   │       │   ├── ta_uls_llm.py
│   │       │   ├── tau_uls_wavecaster_enhanced.py
│   │       │   ├── tauls_model.py
│   │       │   ├── tauls_transformer.py
│   │       │   └── unified_quantum_llm_system.py
│   │       ├── neural/
│   │       │   ├── __init__.py
│   │       │   ├── bciloop.py
│   │       │   ├── bi-inrefernce.py
│   │       │   ├── convert.py
│   │       │   ├── dianne_polyserve.py
│   │       │   ├── enhanced_display_playground.py
│   │       │   ├── enhanced_graph_store.py
│   │       │   ├── enhanced_vector_index.py
│   │       │   ├── enhanced_wavecaster.py
│   │       │   ├── fp8_cast_bf16.py
│   │       │   ├── sweet integrated_training_system.py
│   │       │   ├── tdcs_enhanced_recovery.py
│   │       │   ├── thz_coherence_wearable_spec.py
│   │       │   ├── unitary_mixer.py
│   │       │   └── yarn_transformer.py
│   │       ├── quantum/
│   │       │   ├── __init__.py
│   │       │   ├── holographic_memory_simple.py
│   │       │   ├── holographic_memory_system.py
│   │       │   ├── lattice.py
│   │       │   ├── quantum_cognitive_processor.py
│   │       │   ├── quantum_holographic_knowledge_synthesis.py
│   │       │   ├── quantum_knowledge_database.py
│   │       │   ├── quantum_knowledge_demo.py
│   │       │   ├── quantum_knowledge_processing.py
│   │       │   ├── quantum_limps_demo.py
│   │       │   ├── quantum_limps_integration.py
│   │       │   ├── quantum_llm_interface.py
│   │       │   ├── yhwh_abcr_integration.py
│   │       │   ├── yhwh_demo_interactive.py
│   │       │   └── yhwh_soliton_field_physics.py
│   │       └── utils/
│   │           ├── __init__.py
│   │           ├── config.py
│   │           ├── crd.py
│   │           ├── crd_engine.py
│   │           ├── crypto.py
│   │           ├── db.py
│   │           ├── domain_mapping.py
│   │           ├── find_wallet_artifacts.py
│   │           ├── graph_store.py
│   │           ├── health.py
│   │           ├── link.py
│   │           ├── memories.py
│   │           ├── memory_event.py
│   │           ├── phrain.py
│   │           ├── play.py
│   │           ├── prime.py
│   │           ├── qgi.py
│   │           ├── ranker.py
│   │           ├── retrieval.py
│   │           ├── soulpack.py
│   │           ├── soulpack_meta.py
│   │           ├── soulpacks.py
│   │           ├── stub_modules.py
│   │           ├── suggestions.py
│   │           ├── tools.py
│   │           ├── UNIFIED_COHERENCE_INTEGRATION_ALGORITHM.py
│   │           └── vector_index.py
│   ├── tests/
│   │   ├── llm/
│   │   │   ├── __init__.py
│   │   │   └── test_restoration.py
│   │   ├── smoke_adapters.py
│   │   ├── test_llm_orchestrator.py
│   │   └── test_tauls_evaluator.py
│   └── README.md
├── newthought_model/
│   ├── config.json
│   ├── newthought.py
│   ├── README.md
│   └── USAGE_EXAMPLES.md
├── outputs/
│   └── polyserve_demo.wav
├── packaging/
│   └── arch/
│       ├── kgirl-studio
│       ├── kgirl-studio.desktop
│       ├── kgirl-studio.png
│       └── PKGBUILD
├── remote.origin.url/
├── research/
│   ├── efl_iwme_cascade/
│   │   ├── configs/
│   │   │   ├── part1_fast.json
│   │   │   ├── part1_registered.json
│   │   │   ├── part1_replication_pcg.json
│   │   │   ├── part2_fast.json
│   │   │   ├── part2_registered.json
│   │   │   └── part2_replication_pcg.json
│   │   ├── experiments/
│   │   │   ├── __init__.py
│   │   │   ├── layered_coupling.py
│   │   │   ├── partial_observability.py
│   │   │   └── real_data.py
│   │   ├── metrics/
│   │   │   ├── __init__.py
│   │   │   ├── closure.py
│   │   │   ├── coherence.py
│   │   │   ├── description_length.py
│   │   │   └── interventions.py
│   │   ├── models/
│   │   │   ├── __init__.py
│   │   │   ├── baseline.py
│   │   │   ├── cascade.py
│   │   │   ├── efl.py
│   │   │   └── iwme.py
│   │   ├── results/
│   │   │   ├── .gitignore
│   │   │   ├── limits_exploratory.json
│   │   │   ├── limits_exploratory.txt
│   │   │   ├── part1_registered.json
│   │   │   ├── part1_registered.txt
│   │   │   ├── part1_replication_pcg.json
│   │   │   ├── part1_replication_pcg.txt
│   │   │   ├── part2_registered.json
│   │   │   ├── part2_registered.txt
│   │   │   ├── part2_replication_pcg.json
│   │   │   └── part2_replication_pcg.txt
│   │   ├── tests/
│   │   │   ├── __init__.py
│   │   │   ├── test_checks.py
│   │   │   ├── test_experiments.py
│   │   │   ├── test_limits.py
│   │   │   ├── test_metrics.py
│   │   │   ├── test_models.py
│   │   │   ├── test_real_data.py
│   │   │   ├── test_registration.py
│   │   │   ├── test_streams.py
│   │   │   └── test_verdicts.py
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   ├── AMENDMENTS.md
│   │   ├── checks.py
│   │   ├── host.py
│   │   ├── limits.py
│   │   ├── PREREGISTRATION.md
│   │   ├── PREREGISTRATION_PART2.md
│   │   ├── README.md
│   │   ├── RESULTS.md
│   │   └── streams.py
│   ├── iwme/
│   │   ├── figures/
│   │   │   ├── fig_bifurcation.pdf
│   │   │   ├── fig_cascades.pdf
│   │   │   ├── fig_irt.pdf
│   │   │   ├── fig_retention.pdf
│   │   │   └── fig_wake_persist.pdf
│   │   ├── .gitignore
│   │   ├── IWME_Phase0-3.pdf
│   │   ├── IWME_Phase0-3.tex
│   │   └── verification_table.tex
│   ├── life/
│   │   ├── originals/
│   │   │   ├── Algorithmic_Life_Equation_Mathematics.tex
│   │   │   ├── life_simulator.py
│   │   │   ├── Minimal_Algorithmic_Life_Equation.pdf
│   │   │   ├── Minimal_Algorithmic_Life_Equation.tex
│   │   │   └── The_Thermodynamics_of_Being_Revised_Manuscript.pdf
│   │   └── README.md
│   ├── nihiline/
│   │   ├── originals/
│   │   │   ├── bloom_bridge.py
│   │   │   ├── bloom_bridge1.py
│   │   │   ├── Code_transcripture
│   │   │   ├── Core_proc-whore.Py
│   │   │   ├── nihil_leverage.py
│   │   │   ├── nihiline_full-1.py
│   │   │   ├── phase_topology_lab.py
│   │   │   └── qincrs_criticality_bridge.py
│   │   └── README.md
│   ├── qwen4_council_experimental/
│   │   ├── council_v2/
│   │   │   ├── __init__.py
│   │   │   ├── corpora.py
│   │   │   ├── discovery.py
│   │   │   ├── gates.py
│   │   │   ├── lm.py
│   │   │   ├── methods.py
│   │   │   ├── production_council.py
│   │   │   ├── runtime.py
│   │   │   └── server.py
│   │   ├── exp_qlora/
│   │   │   └── requirements_qlora_lock.txt
│   │   ├── scripts/
│   │   │   ├── build_v6_datasets.py
│   │   │   ├── run_sustained_stress.py
│   │   │   ├── run_v6_eval_suite.py
│   │   │   ├── start_council_v2.fish
│   │   │   ├── start_qwen4_np1_dist.fish
│   │   │   └── train_v6_mesh.py
│   │   ├── tauls_qwen4/
│   │   │   ├── __init__.py
│   │   │   ├── __main__.py
│   │   │   ├── byzantine.py
│   │   │   ├── chaos.py
│   │   │   ├── cli.py
│   │   │   ├── evaluate.py
│   │   │   ├── evolve_loop.py
│   │   │   ├── gguf_profiler.py
│   │   │   ├── holo_index.py
│   │   │   ├── lora_bridge.py
│   │   │   ├── model.py
│   │   │   ├── qlora_exp.py
│   │   │   ├── router.py
│   │   │   ├── supervisory.py
│   │   │   ├── thermal.py
│   │   │   ├── train.py
│   │   │   └── versioning.py
│   │   ├── tests/
│   │   │   ├── test_byzantine.py
│   │   │   ├── test_council_v2.py
│   │   │   ├── test_mesh.py
│   │   │   ├── test_qlora_exp.py
│   │   │   ├── test_resilience.py
│   │   │   └── test_supervisory.py
│   │   ├── COUNCIL_V2_SOURCE_MANIFEST.sha256
│   │   └── README.md
│   ├── resonance/
│   │   ├── originals/
│   │   │   └── quaternary_hyperspatial_rvse_v2_1.py
│   │   └── README.md
│   ├── resonant_council/
│   │   ├── audit.py
│   │   └── README.md
│   ├── ADD_TO_PAPER_cosmology_citation.tex
│   ├── Algorithm.TX
│   ├── ALGORythm.tex
│   ├── CN118374327A.pdf
│   ├── Cognitive_Renewal_Dynamics_FINAL.tex
│   ├── eGoG_OMEGAPROTOCOL_2025-11-04_145346.pdf
│   ├── newfile.TX
│   ├── NSF 25-509_ Emerging Mathematics in Biology (eMB) _ NSF - National Science Foundation.PDF
│   └── Palgorithms.tex 
├── scripts/
│   ├── dual/
│   │   ├── systemd/
│   │   │   ├── kgirl-dual-nightly.service
│   │   │   └── kgirl-dual-nightly.timer
│   │   └── train_lora.py
│   ├── guild/
│   │   ├── m0_a1_gpu_probe.py
│   │   ├── m0_chaos_check.py
│   │   ├── m0_checkpoint_counts.py
│   │   ├── m0_power_table.py
│   │   └── m0_sandbox.sh
│   ├── hooks/
│   │   └── pre-push
│   ├── router/
│   │   └── build_kgvecd.sh
│   ├── setup/
│   │   ├── .dockerignore
│   │   ├── activate
│   │   ├── activate.csh
│   │   ├── activate.fish
│   │   ├── Activate.ps1
│   │   ├── Dockerfile
│   │   ├── INSTALL_ALL_SERVICES.sh
│   │   ├── install_fluidsynth_with_soundfonts_osx.sh
│   │   ├── Makefile
│   │   ├── OLLAMA_SETUP_GUIDE.sh
│   │   ├── ram_monitor.sh
│   │   ├── run.sh
│   │   ├── SIMPLE_COPY_PASTE.fish
│   │   ├── start_all_services.sh
│   │   ├── start_lfm2.sh
│   │   ├── start_limps.sh
│   │   ├── START_NOW.sh
│   │   ├── start_qwen.sh
│   │   └── upload_newthought.fish
│   ├── smoke/
│   │   ├── _support.py
│   │   ├── check_all.py
│   │   ├── console_smoke.py
│   │   ├── engineering_tests.py
│   │   ├── hook_tests.py
│   │   ├── land_lanes.py
│   │   ├── land_lanes_tests.py
│   │   ├── merge_preview.py
│   │   ├── merge_preview_tests.py
│   │   ├── mind_smoke.py
│   │   ├── prepush_scan.py
│   │   └── suite_check.py
│   ├── build_stage2_sft.py
│   ├── check_all.sh
│   ├── eval_retrieval.py
│   ├── install_prepush_hook.sh
│   ├── kgirl-harness
│   ├── prep_stage2_artifacts.py
│   ├── prepush_scan.sh
│   ├── run_stage2_trial.py
│   └── tauls_study_2x2.py
├── src/
│   ├── julia/
│   │   ├── __init__.py
│   │   ├── julia_server_script.jl
│   │   ├── mqt.jl
│   │   ├── nurea_backend.jl
│   │   ├── quantum_memory.jl
│   │   ├── quantum_neural_demo.jl
│   │   ├── Server.jl
│   │   ├── server.jl
│   │   ├── setup_limps_service.jl
│   │   ├── tauls_bridge.jl
│   │   └── vibrational_lattice.jl
│   └── kgirl/
│       ├── data_analyzer/
│       │   ├── analysis/
│       │   │   ├── __init__.py
│       │   │   ├── anomaly.py
│       │   │   ├── correlation.py
│       │   │   ├── patterns.py
│       │   │   ├── statistical.py
│       │   │   └── timeseries.py
│       │   ├── ingestion/
│       │   │   ├── __init__.py
│       │   │   ├── loaders.py
│       │   │   ├── schema_detector.py
│       │   │   └── validator.py
│       │   ├── insights/
│       │   │   ├── __init__.py
│       │   │   └── generator.py
│       │   ├── llm/
│       │   │   ├── __init__.py
│       │   │   ├── narrator.py
│       │   │   ├── query_parser.py
│       │   │   └── transformer_backend.py
│       │   ├── models/
│       │   │   ├── __init__.py
│       │   │   ├── dataset.py
│       │   │   └── schemas.py
│       │   ├── orchestrator/
│       │   │   ├── __init__.py
│       │   │   ├── adapter.py
│       │   │   └── pipeline.py
│       │   ├── output/
│       │   │   ├── __init__.py
│       │   │   ├── export.py
│       │   │   └── formatter.py
│       │   ├── streaming/
│       │   │   ├── __init__.py
│       │   │   ├── html_dashboard.py
│       │   │   ├── incremental.py
│       │   │   ├── server.py
│       │   │   └── watcher.py
│       │   ├── tests/
│       │   │   ├── __init__.py
│       │   │   ├── conftest.py
│       │   │   ├── test_analysis.py
│       │   │   ├── test_ingestion.py
│       │   │   ├── test_llm.py
│       │   │   ├── test_orchestrator.py
│       │   │   ├── test_streaming.py
│       │   │   └── test_visualization.py
│       │   ├── visualization/
│       │   │   ├── __init__.py
│       │   │   ├── charts.py
│       │   │   ├── dashboard.py
│       │   │   ├── interactive.py
│       │   │   └── themes.py
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── cli.py
│       │   ├── commands.py
│       │   └── config.py
│       ├── dual/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── adapter_bank.py
│       │   ├── autopilot.py
│       │   ├── channel.py
│       │   ├── coder_server.py
│       │   ├── config.py
│       │   ├── judge.py
│       │   ├── ledger.py
│       │   ├── lora_train.py
│       │   ├── mesh_bridge.py
│       │   ├── mind_a.py
│       │   ├── vram.py
│       │   └── wiring.py
│       ├── ecse/
│       │   ├── aegis/
│       │   │   ├── __init__.py
│       │   │   ├── compiler.py
│       │   │   ├── gate.py
│       │   │   └── invariants.py
│       │   ├── counterexample/
│       │   │   ├── __init__.py
│       │   │   ├── branch.py
│       │   │   └── mutators.py
│       │   ├── dial/
│       │   │   ├── __init__.py
│       │   │   ├── config.py
│       │   │   ├── controller.py
│       │   │   └── presets.py
│       │   ├── evolve/
│       │   │   ├── __init__.py
│       │   │   ├── loop.py
│       │   │   └── promotion.py
│       │   ├── harness/
│       │   │   ├── __init__.py
│       │   │   ├── budget.py
│       │   │   └── runner.py
│       │   ├── judge/
│       │   │   ├── __init__.py
│       │   │   ├── diagnose.py
│       │   │   └── distill.py
│       │   ├── lempo/
│       │   │   ├── __init__.py
│       │   │   ├── bonds.py
│       │   │   ├── operators.py
│       │   │   └── telemetry.py
│       │   ├── mwn/
│       │   │   ├── __init__.py
│       │   │   ├── coherence.py
│       │   │   ├── graph.py
│       │   │   └── ricci.py
│       │   └── __init__.py
│       ├── efl/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── closure.py
│       │   ├── coherence.py
│       │   ├── law.py
│       │   ├── trajectories.py
│       │   ├── verify.py
│       │   └── wake.py
│       ├── eos_moe/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── constants.py
│       │   ├── corpus.py
│       │   ├── gates.py
│       │   ├── math_core.py
│       │   ├── prime_store.py
│       │   └── router.py
│       ├── evolve/
│       │   ├── problems/
│       │   │   ├── __init__.py
│       │   │   ├── assay.py
│       │   │   ├── fuel.py
│       │   │   └── life.py
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── chaos.py
│       │   ├── mapelites.py
│       │   ├── pareto.py
│       │   ├── plots.py
│       │   └── space.py
│       ├── fboy/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── addressing.py
│       │   ├── basin.py
│       │   ├── fpc.py
│       │   ├── local_runtime.py
│       │   ├── real_fboy.py
│       │   ├── self_model.py
│       │   ├── signatures.py
│       │   ├── sobinlex.py
│       │   ├── sobinlex_catalog.py
│       │   ├── torch_council.py
│       │   └── torch_council_followup.py
│       ├── flash1214/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── cli.py
│       │   ├── corpus_eval.py
│       │   ├── eval_temper.py
│       │   ├── gguf_inspect.py
│       │   ├── recipes.py
│       │   ├── studio_panel.py
│       │   ├── translator.py
│       │   ├── vessel_registry.py
│       │   └── working_form.py
│       ├── guild/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── calibration.py
│       │   ├── cli.py
│       │   ├── contracts.py
│       │   ├── corroboration.py
│       │   ├── delta.py
│       │   ├── experts.py
│       │   ├── features.py
│       │   ├── identity.py
│       │   ├── idiom.py
│       │   ├── ledger.py
│       │   ├── main.py
│       │   ├── mode.py
│       │   ├── quotas.py
│       │   ├── registry.py
│       │   ├── review.py
│       │   ├── router.py
│       │   ├── scorer.py
│       │   ├── support.py
│       │   ├── thermal_cpu.py
│       │   ├── tombstones.py
│       │   └── trainer.py
│       ├── harness/
│       │   ├── agent_service/
│       │   │   ├── __init__.py
│       │   │   ├── daemon.py
│       │   │   ├── engine.py
│       │   │   ├── jobrun.py
│       │   │   ├── jobs.py
│       │   │   ├── policy.py
│       │   │   ├── risk_gate.py
│       │   │   ├── symbols.py
│       │   │   ├── tools.py
│       │   │   └── workspaces.py
│       │   ├── atlas/
│       │   │   ├── router/
│       │   │   │   └── kgvecd.c
│       │   │   ├── __init__.py
│       │   │   ├── chunks.py
│       │   │   ├── graph.py
│       │   │   ├── instances.py
│       │   │   ├── overlay.py
│       │   │   ├── parse.py
│       │   │   ├── retrieval.py
│       │   │   ├── secrets.py
│       │   │   ├── sources.py
│       │   │   ├── store.py
│       │   │   └── vectors.py
│       │   ├── console/
│       │   │   ├── static/
│       │   │   │   ├── app.js
│       │   │   │   ├── deck.js
│       │   │   │   ├── index.html
│       │   │   │   └── style.css
│       │   │   ├── __init__.py
│       │   │   ├── capabilities.py
│       │   │   ├── core.py
│       │   │   ├── server.py
│       │   │   └── store.py
│       │   ├── helix/
│       │   │   ├── __init__.py
│       │   │   ├── __main__.py
│       │   │   ├── evaluate.py
│       │   │   ├── harness.py
│       │   │   ├── ledger.py
│       │   │   ├── prompt.py
│       │   │   ├── protocol.py
│       │   │   ├── state.py
│       │   │   └── store.py
│       │   ├── hermes/
│       │   │   ├── __init__.py
│       │   │   ├── bus.py
│       │   │   └── router.py
│       │   ├── holo/
│       │   │   ├── __init__.py
│       │   │   ├── __main__.py
│       │   │   ├── build.py
│       │   │   ├── infer.py
│       │   │   └── store.py
│       │   ├── jev/
│       │   │   ├── __init__.py
│       │   │   ├── agent.py
│       │   │   ├── browser_env.py
│       │   │   ├── code_env.py
│       │   │   ├── env.py
│       │   │   ├── intuition.py
│       │   │   ├── ops.py
│       │   │   ├── risk.py
│       │   │   └── swarm.py
│       │   ├── llm/
│       │   │   ├── __init__.py
│       │   │   ├── anthropic_backend.py
│       │   │   ├── base.py
│       │   │   ├── gpu.py
│       │   │   ├── ollama_backend.py
│       │   │   ├── openai_backend.py
│       │   │   ├── profiles.py
│       │   │   ├── remote_small.py
│       │   │   ├── schemas.py
│       │   │   ├── scripted.py
│       │   │   ├── tauls_backend.py
│       │   │   └── weights.py
│       │   ├── mind/
│       │   │   ├── __init__.py
│       │   │   ├── _suite_runner.py
│       │   │   ├── budget.py
│       │   │   ├── build_spec.py
│       │   │   ├── builder.py
│       │   │   ├── conversations.py
│       │   │   ├── desktop.py
│       │   │   ├── evolve.py
│       │   │   ├── intuition.py
│       │   │   ├── mind.py
│       │   │   ├── reflect.py
│       │   │   ├── rules.py
│       │   │   ├── sandbox.py
│       │   │   ├── suites.py
│       │   │   ├── text.py
│       │   │   ├── tools.py
│       │   │   ├── workspace.py
│       │   │   └── writer.py
│       │   ├── soup/
│       │   │   ├── __init__.py
│       │   │   ├── curator.py
│       │   │   ├── evolve_link.py
│       │   │   ├── pool.py
│       │   │   └── qincrs_gate.py
│       │   ├── ui/
│       │   │   ├── __init__.py
│       │   │   ├── app.py
│       │   │   └── backend.py
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── assistant.py
│       │   ├── cli.py
│       │   ├── cli_mind.py
│       │   ├── cpu.py
│       │   ├── doctor.py
│       │   ├── edge_startup.py
│       │   ├── mcp_server.py
│       │   ├── metabolism.py
│       │   ├── nexus.py
│       │   ├── report.py
│       │   ├── sft.py
│       │   ├── skills.py
│       │   └── util.py
│       ├── iwme/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── attention.py
│       │   ├── cascade.py
│       │   ├── core.py
│       │   ├── irt.py
│       │   ├── plots.py
│       │   ├── source_e.py
│       │   ├── sources.py
│       │   ├── verify.py
│       │   └── wake.py
│       ├── life/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── analysis.py
│       │   ├── chaos.py
│       │   ├── continuous.py
│       │   ├── core.py
│       │   ├── experiments.py
│       │   └── replication.py
│       ├── neutronics/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── dataset.py
│       │   └── surrogate.py
│       ├── nihiline/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── amplification.py
│       │   ├── array.py
│       │   ├── bloom.py
│       │   ├── calibration.py
│       │   ├── patent.py
│       │   ├── plots.py
│       │   ├── protocol.py
│       │   └── pulse.py
│       ├── resonance/
│       │   ├── __init__.py
│       │   ├── fractal.py
│       │   ├── pll.py
│       │   ├── spiking.py
│       │   └── topology.py
│       ├── studio/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── engine.py
│       │   └── server.py
│       ├── tauls/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── chaos.py
│       │   ├── cli.py
│       │   ├── data.py
│       │   ├── holo.py
│       │   ├── hpsearch.py
│       │   ├── improve.py
│       │   ├── julia_bridge.py
│       │   ├── lgd_lr.py
│       │   ├── model.py
│       │   ├── morph.py
│       │   ├── plan.py
│       │   ├── session_evolve.py
│       │   ├── thermal.py
│       │   ├── tokenizer.py
│       │   ├── train.py
│       │   └── weight_bank.py
│       ├── temper/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── gate.py
│       │   ├── run.py
│       │   └── suite.py
│       ├── vessel/
│       │   ├── __init__.py
│       │   ├── __main__.py
│       │   ├── _glyph.py
│       │   ├── autopilot.py
│       │   ├── corpus.py
│       │   ├── demo.py
│       │   ├── geometry.py
│       │   ├── invariance.py
│       │   ├── landscape.py
│       │   ├── matrixdb.py
│       │   ├── persona.py
│       │   ├── rsi_demo.py
│       │   ├── signature.py
│       │   ├── steer.py
│       │   ├── substrate.py
│       │   ├── torch_substrate.py
│       │   └── vessel.py
│       ├── __init__.py
│       ├── hardware.py
│       ├── main.py
│       ├── numbskull.py
│       ├── nurea_backend.py
│       ├── paths.py
│       ├── setup.py
│       ├── suite_status.py
│       └── telemetry.py
├── tests/
│   ├── dual/
│   │   ├── __init__.py
│   │   ├── test_adapter_bank.py
│   │   ├── test_autopilot.py
│   │   ├── test_channel.py
│   │   ├── test_config.py
│   │   ├── test_judge.py
│   │   ├── test_ledger.py
│   │   ├── test_lora.py
│   │   ├── test_mesh_bridge.py
│   │   ├── test_mind_a.py
│   │   └── test_vram.py
│   ├── ecse/
│   │   ├── __init__.py
│   │   ├── test_budget.py
│   │   ├── test_dial.py
│   │   ├── test_formal_roundtrip.py
│   │   ├── test_gate_abort.py
│   │   ├── test_invariant_lifecycle.py
│   │   ├── test_lempo_conservation.py
│   │   └── test_mwn_coherence.py
│   ├── efl/
│   │   └── test_efl.py
│   ├── eos_moe/
│   │   ├── __init__.py
│   │   └── test_eos_moe.py
│   ├── evolve/
│   │   ├── __init__.py
│   │   └── test_evolve.py
│   ├── fault_injection/
│   │   ├── __init__.py
│   │   └── suite.yaml
│   ├── fboy/
│   │   ├── __init__.py
│   │   ├── test_fboy.py
│   │   ├── test_local_runtime.py
│   │   ├── test_sobinlex.py
│   │   └── test_toy_council_torch.py
│   ├── flash1214/
│   │   ├── __init__.py
│   │   ├── test_flash1214.py
│   │   ├── test_phases_5_7.py
│   │   ├── test_second_engineer_audit.py
│   │   └── test_working_form.py
│   ├── guild/
│   │   ├── __init__.py
│   │   ├── test_component0.py
│   │   ├── test_i1_mode_equivalence.py
│   │   ├── test_i2_zero_llm_fastpath.py
│   │   ├── test_i3_risk_gate_untouched.py
│   │   ├── test_i4_latency_and_timeout.py
│   │   ├── test_i5_session_isolation.py
│   │   ├── test_i6_unreviewed_never_promoted.py
│   │   ├── test_i7_chain_identity.py
│   │   ├── test_i8_degrade_and_yield.py
│   │   ├── test_m1_core.py
│   │   └── test_m3_safety.py
│   ├── harness/
│   │   ├── console/
│   │   │   ├── __init__.py
│   │   │   ├── test_build_explain.py
│   │   │   ├── test_code_watch.py
│   │   │   ├── test_daemon_bridge.py
│   │   │   ├── test_flash1214_studio.py
│   │   │   ├── test_gpu.py
│   │   │   ├── test_helix_holo_api.py
│   │   │   ├── test_jobs.py
│   │   │   ├── test_lanes.py
│   │   │   ├── test_mobile_efl.py
│   │   │   ├── test_nexus_studio.py
│   │   │   ├── test_pocket.py
│   │   │   ├── test_post_jobs.py
│   │   │   ├── test_rescue.py
│   │   │   ├── test_rules_meta.py
│   │   │   ├── test_rules_panel.py
│   │   │   ├── test_security.py
│   │   │   └── test_turn_meta.py
│   │   ├── hw/
│   │   │   ├── __init__.py
│   │   │   ├── test_assistant_discovery.py
│   │   │   ├── test_atlas_store_hw.py
│   │   │   ├── test_cpu.py
│   │   │   ├── test_kgvecd_large.py
│   │   │   ├── test_remote_small.py
│   │   │   └── test_retrieval_hw.py
│   │   ├── jev/
│   │   │   ├── __init__.py
│   │   │   ├── test_context.py
│   │   │   ├── test_false_positives.py
│   │   │   ├── test_schemas.py
│   │   │   ├── test_staged_trajectories.py
│   │   │   └── test_tracebacks.py
│   │   ├── lane_a/
│   │   │   ├── __init__.py
│   │   │   └── test_lane_a.py
│   │   ├── memory/
│   │   │   ├── __init__.py
│   │   │   ├── test_evolve_link.py
│   │   │   ├── test_holo_routing.py
│   │   │   ├── test_matrixdb_batch.py
│   │   │   ├── test_metabolism_bus.py
│   │   │   ├── test_metabolism_save.py
│   │   │   ├── test_reflect_consolidation.py
│   │   │   └── test_skills_idempotent.py
│   │   ├── mind/
│   │   │   ├── __init__.py
│   │   │   ├── test_budget.py
│   │   │   ├── test_builder.py
│   │   │   ├── test_builder_upgrade.py
│   │   │   ├── test_cli_mind.py
│   │   │   ├── test_conversations.py
│   │   │   ├── test_desktop.py
│   │   │   ├── test_evolve.py
│   │   │   ├── test_intuition_context.py
│   │   │   ├── test_mind.py
│   │   │   ├── test_reflect.py
│   │   │   ├── test_reflector.py
│   │   │   ├── test_rules.py
│   │   │   ├── test_sandbox.py
│   │   │   ├── test_suites.py
│   │   │   ├── test_text.py
│   │   │   ├── test_tools.py
│   │   │   ├── test_weights_and_exec.py
│   │   │   ├── test_workspace.py
│   │   │   └── test_writer.py
│   │   ├── soup/
│   │   │   ├── __init__.py
│   │   │   ├── fakes.py
│   │   │   ├── test_soup_fixes.py
│   │   │   └── test_soup_hybrid.py
│   │   ├── ui/
│   │   │   ├── __init__.py
│   │   │   ├── fakes.py
│   │   │   ├── test_app.py
│   │   │   ├── test_backend.py
│   │   │   └── test_entry.py
│   │   ├── wave0/
│   │   │   ├── __init__.py
│   │   │   └── test_wave0.py
│   │   ├── __init__.py
│   │   ├── _fixtures.py
│   │   ├── test_agent_service.py
│   │   ├── test_apply_transaction.py
│   │   ├── test_assistant_mcp.py
│   │   ├── test_atlas.py
│   │   ├── test_browser.py
│   │   ├── test_chunks.py
│   │   ├── test_cli.py
│   │   ├── test_doctor.py
│   │   ├── test_edge_startup.py
│   │   ├── test_hermes.py
│   │   ├── test_index_legacy_skip.py
│   │   ├── test_intuition_learning.py
│   │   ├── test_intuition_skills.py
│   │   ├── test_jev.py
│   │   ├── test_jobs.py
│   │   ├── test_metabolism.py
│   │   ├── test_nexus.py
│   │   ├── test_openai_backend.py
│   │   ├── test_overlay.py
│   │   ├── test_privacy.py
│   │   ├── test_qincrs.py
│   │   ├── test_retrieval.py
│   │   ├── test_risk_gate.py
│   │   ├── test_scripted.py
│   │   ├── test_secrets.py
│   │   ├── test_session_guard.py
│   │   ├── test_sft.py
│   │   ├── test_soup.py
│   │   └── test_symbols.py
│   ├── helix/
│   │   ├── __init__.py
│   │   ├── _fixtures.py
│   │   ├── test_cli.py
│   │   ├── test_evaluate.py
│   │   ├── test_grounding.py
│   │   ├── test_harness.py
│   │   ├── test_holo_verb.py
│   │   ├── test_ledger.py
│   │   ├── test_protocol.py
│   │   └── test_state.py
│   ├── holo/
│   │   ├── __init__.py
│   │   ├── _fixtures.py
│   │   ├── test_infer.py
│   │   └── test_store.py
│   ├── integration/
│   │   ├── __init__.py
│   │   ├── test_cognitive_network.py
│   │   ├── test_consensus.py
│   │   ├── test_coupled_manifolds.py
│   │   ├── test_emergent_system.py
│   │   ├── test_fuel_evolve.py
│   │   ├── test_holographic_memory.py
│   │   ├── test_neutronics.py
│   │   ├── test_numbskull.py
│   │   └── test_nurea_backend.py
│   ├── iwme/
│   │   ├── __init__.py
│   │   ├── test_attention.py
│   │   ├── test_cascade.py
│   │   ├── test_core.py
│   │   ├── test_irt.py
│   │   ├── test_source_e.py
│   │   ├── test_sources.py
│   │   ├── test_verify.py
│   │   └── test_wake.py
│   ├── life/
│   │   ├── __init__.py
│   │   ├── test_analysis.py
│   │   └── test_core.py
│   ├── nihiline/
│   │   ├── __init__.py
│   │   ├── test_core.py
│   │   └── test_dynamics.py
│   ├── p1/
│   │   ├── __init__.py
│   │   ├── test_read_audit.py
│   │   └── test_screen.py
│   ├── p1_exec/
│   │   ├── __init__.py
│   │   └── test_suite_integrity.py
│   ├── resonance/
│   │   ├── __init__.py
│   │   └── test_resonance.py
│   ├── resonant_council/
│   │   └── test_audit.py
│   ├── studio/
│   │   ├── __init__.py
│   │   ├── test_engine.py
│   │   └── test_launcher.py
│   ├── tauls/
│   │   ├── __init__.py
│   │   ├── test_chaos_hardening.py
│   │   ├── test_julia_bridge.py
│   │   ├── test_kgirl.py
│   │   ├── test_lgd_lr.py
│   │   ├── test_lifecycle.py
│   │   ├── test_model.py
│   │   ├── test_thermal.py
│   │   ├── test_tokenizer_data.py
│   │   └── test_train.py
│   ├── temper/
│   │   ├── __init__.py
│   │   ├── test_gate.py
│   │   ├── test_guard.py
│   │   ├── test_run.py
│   │   └── test_stage2_fixes.py
│   ├── vessel/
│   │   ├── __init__.py
│   │   ├── test_autopilot.py
│   │   ├── test_geometry.py
│   │   ├── test_landscape.py
│   │   ├── test_matrixdb.py
│   │   ├── test_substrate_steer.py
│   │   ├── test_torch.py
│   │   └── test_vessel.py
│   ├── test_budget.py
│   ├── test_dial.py
│   ├── test_gate_abort.py
│   ├── test_invariant_lifecycle.py
│   ├── test_lempo_conservation.py
│   ├── test_mwn_coherence.py
│   └── test_suite_status.py
├── tools/
│   ├── helix_kernel/
│   │   ├── helix_kernel.py
│   │   ├── README.md
│   │   └── run_tests.py
│   ├── mobile/
│   │   ├── export_travel_pack.py
│   │   ├── kgirl-mobile-bridge.sh
│   │   └── README.md
│   ├── p1/
│   │   ├── __init__.py
│   │   ├── common.py
│   │   ├── fixtures.json
│   │   ├── MANIFEST.json
│   │   ├── read_audit.py
│   │   ├── README.md
│   │   ├── screen-report.json
│   │   └── screen.py
│   ├── p1_exec/
│   │   ├── __init__.py
│   │   ├── ast_tasks.py
│   │   ├── boundary_tasks.py
│   │   ├── cli_tasks.py
│   │   ├── config_tasks.py
│   │   ├── corpus.py
│   │   ├── MANIFEST.json
│   │   ├── multifile_tasks.py
│   │   ├── runner.py
│   │   ├── single.py
│   │   ├── stateful_tasks.py
│   │   └── test_tasks.py
│   ├── pocket/
│   │   ├── phone/
│   │   │   ├── bootstrap.sh
│   │   │   ├── env.sh
│   │   │   ├── Modelfile.llama3.2-3b
│   │   │   └── start.sh
│   │   ├── tests/
│   │   │   └── test_pocket.py
│   │   ├── .gitignore
│   │   ├── kgirl-pocket
│   │   ├── push-model.sh
│   │   └── README.md
│   ├── release/
│   │   ├── inventory.py
│   │   └── verify_build.py
│   ├── rescue/
│   │   ├── references/
│   │   │   └── platforms.md
│   │   ├── scripts/
│   │   │   ├── platforms/
│   │   │   │   ├── __init__.py
│   │   │   │   ├── agy.py
│   │   │   │   ├── claude.py
│   │   │   │   ├── codex.py
│   │   │   │   └── qwen.py
│   │   │   ├── install.sh
│   │   │   ├── rescue.py
│   │   │   └── rescue_model.py
│   │   ├── tests/
│   │   │   ├── test_core.py
│   │   │   └── test_platforms.py
│   │   ├── .gitignore
│   │   └── SKILL.md
│   ├── web/
│   │   ├── www/
│   │   │   ├── cgi-bin/
│   │   │   │   └── api
│   │   │   └── index.html
│   │   ├── deploy.sh
│   │   └── README.md
│   ├── __init__.py
│   ├── certify_matrix.py
│   ├── matrix_manifest.py
│   └── README.md
├── .env.example
├── .gitattributes
├── .gitignore
├── .mcp.json
├── ARCHITECTURE.md
├── BUILD_REPORT_20261224.md
├── CLAUDE.md
├── dec6
├── DESIGN_LOG.md
├── ECSE_ACCEPTANCE.md
├── ECSE_TRACE.md
├── FINAL_SUITE_REPORT_20261224.md
├── HANDOFF.md
├── LICENSE
├── LICENSES/DeepSeek-MIT.txt
├── memory_event.schema.json
├── ORGANIZATION.md
├── pyproject.toml
├── quat5
├── README.md
├── requirements-numbskull.txt
├── requirements-tauls.txt
├── requirements.txt
├── requirements.txt.backup
├── revsu6
└── soulpack.schema.json
```

## 7. Runtime state tree (~/.kgirl/dual)

```text
~/.kgirl/dual/
├── adapters/
│   ├── gguf/
│   │   └── qwen2.5-coder-1.5b-f16.gguf
│   ├── registry/
│   │   ├── active/
│   │   │   └── manifest.json
│   │   ├── candidates/
│   │   │   ├── cand-1d9846c90773.json
│   │   │   └── cand-9c79328e009a.json
│   │   ├── vessels/
│   │   │   ├── 1d9846c907732e222ae15f32b223d2396bd17f632ba9b14a2bed34dc90473d1c/
│   │   │   │   └── manifest.json
│   │   │   └── 9c79328e009a8378bc0472701a5568ffb28a03f6ab06dd824dbf50a071345290/
│   │   │       └── manifest.json
│   │   └── registry.db
│   ├── smoke-v1/
│   │   ├── checkpoint-25/
│   │   │   ├── adapter_config.json
│   │   │   ├── adapter_model.safetensors
│   │   │   ├── README.md
│   │   │   └── resume_state.json
│   │   ├── checkpoint-50/
│   │   │   ├── adapter_config.json
│   │   │   ├── adapter_model.safetensors
│   │   │   ├── README.md
│   │   │   └── resume_state.json
│   │   ├── final/
│   │   │   ├── adapter_config.json
│   │   │   ├── adapter_model.safetensors
│   │   │   ├── lora.gguf
│   │   │   └── README.md
│   │   ├── base_sha256.json
│   │   └── train_report.json
│   └── smoke-v1.log
├── channel/
│   └── session_sft.jsonl
├── coder/
│   ├── coder.log
│   └── coder.pid
├── data/
│   └── verified_python_v1.jsonl
├── judge/
│   ├── judge.log
│   └── judge.pid
├── mind_a/
│   ├── lifecycle/
│   │   ├── active/
│   │   │   ├── inference.pt
│   │   │   ├── manifest.json
│   │   │   ├── memory.json
│   │   │   ├── memory.npz
│   │   │   ├── model.pt
│   │   │   └── tokenizer.json
│   │   ├── data/
│   │   │   ├── manifest.jsonl
│   │   │   ├── meta.json
│   │   │   ├── train.bin
│   │   │   └── val.bin
│   │   ├── generations/
│   │   │   ├── gen_0001/
│   │   │   │   ├── inference.pt
│   │   │   │   ├── manifest.json
│   │   │   │   ├── memory.json
│   │   │   │   ├── memory.npz
│   │   │   │   ├── model.pt
│   │   │   │   └── tokenizer.json
│   │   │   └── gen_0002/
│   │   │       ├── inference.pt
│   │   │       ├── manifest.json
│   │   │       ├── memory.json
│   │   │       ├── memory.npz
│   │   │       ├── model.pt
│   │   │       └── tokenizer.json
│   │   ├── sessions/
│   │   │   ├── session_0001/
│   │   │   │   ├── improve/
│   │   │   │   │   ├── improved.pt
│   │   │   │   │   ├── memory_round1.npz
│   │   │   │   │   ├── memory_round2.npz
│   │   │   │   │   └── telemetry.json
│   │   │   │   └── session_sft.jsonl
│   │   │   └── session_0002/
│   │   │       ├── improve/
│   │   │       │   ├── improved.pt
│   │   │       │   ├── memory_round1.npz
│   │   │       │   ├── memory_round2.npz
│   │   │       │   └── telemetry.json
│   │   │       └── session_sft.jsonl
│   │   ├── history.jsonl
│   │   └── weights.db
│   └── mesh/
│       ├── entry.json
│       ├── holo_memory.json
│       ├── holo_memory.npz
│       ├── manifest.json
│       └── mesh_model.pt
└── ledger.db
└── models/Qwen2.5-Coder-1.5B/  (HF base: config.json, model.safetensors 3.09 GB, tokenizer files)
```

## 8. External weight inventory (not in repo; SHA-pinned where used)

| Artifact | Path | Size | Status |
|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL shard 1 | ~/Qwen4/models/qwen4-gguf/UD-Q4_K_XL/…00001-of-00002.gguf | 24.7 GB | judge base |
| Qwen4-35B-A3B UD-Q4_K_XL shard 2 | ~/Qwen4/models/qwen4-gguf/UD-Q4_K_XL/…00002-of-00002.gguf | 11.5 GB | judge base (--ple) |
| Qwen4 MTP draft | ~/Qwen4/models/qwen4-gguf/MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf | 1.5 GB | speculative draft |
| TA-ULS mesh v1-mesh-s | ~/Qwen4/runs/tauls_qwen4_mesh/mesh_model.pt | 175 MB | pinned SHA 28adef7c…; council specialist |
| Qwen2.5-Coder-1.5B HF base | ~/.kgirl/dual/models/Qwen2.5-Coder-1.5B/model.safetensors | 3.09 GB | LoRA base (Apache-2.0) |
| Coder base GGUF f16 | ~/.kgirl/dual/adapters/gguf/qwen2.5-coder-1.5b-f16.gguf | 3.09 GB | converted; sealed vessel |
| LoRA smoke adapter | ~/.kgirl/dual/adapters/smoke-v1/final/lora.gguf | 5.6 MB | pipeline smoke; quality unmeasured |
| DeepSeek-R1-Distill-Qwen-7B Q4_K_M | ~/AURIC_OCTITRICE/thepath/…gguf | 4.7 GB | available |
| LFM2-8B-A1B safetensors | ~/AURIC_OCTITRICE/LFM2-8B-A1B/ | 29 GB | available |
| Flash-1214 core GGUFs | ~/DeepSeek-V4.1-Flash-1214-Cloudroom-GGUF/ | 901 GiB | ABSENT (32-byte auth stubs) — HOLD |
| Ollama models | /usr/share/ollama/.ollama/models/ | 32 GB | qwen2.5-coder 1.5b/7b/14b etc. |
