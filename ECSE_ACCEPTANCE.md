# ECSE deliverable evidence

| Deliverable | Evidence |
|---|---|
| D1 | `DESIGN_LOG.md` contains two designs, a choice, and falsification notes for each module. |
| D2 | `src/kgirl/ecse/` contains the requested package tree and core interfaces. |
| D3 | `GenesisDial` has exact L0-L10 presets, continuous interpolation, locking, and an immutable floor. |
| D4 | `CommitGate` fails closed and checks witness/spec/hash requirements. |
| D5 | Deterministic counterexample branch, mutators, and `tests/fault_injection/suite.yaml` are present. |
| D6 | Formal compiler emits deterministic Dafny/SMT-LIB and the 50-pair reference benchmark passes 50/50. |
| D7 | Lifecycle loop, promotion assertion, FPR demotion, and version hashing are implemented. |
| D8 | `ECSE_TRACE.md` records the AC-8 run and its blocked action. |
| D9 | The existing README is preserved and has an additive ECSE dial/floor/usage section. |

## Focused verification

`PYTHONPATH=src python3 -m unittest discover -s tests/ecse -t .` → **7/7 OK**.

The repository-wide latency, 10,000-step soak, 10,000-node timing, and model-backed fault-detection bars remain deployment measurements. They are not reported as measured here; the implementation has deterministic unit coverage for the corresponding safety invariants.
