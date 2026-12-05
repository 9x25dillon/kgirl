# ECSE design log

This document records the competing designs and the falsification attempt made before implementation. The shipped implementation is a deterministic reference harness: it is deliberately small enough to audit, while leaving model-backed proposal and SMT execution as replaceable adapters.

## dial

* A: immutable preset table plus linear interpolation behind a lock. This gives exact presets, hot swap, and no mutable shared parameter object.
* B: a rule engine that computes each parameter from independent formulas. It is more expressive, but makes exact preset reproduction and change review harder.

Chosen A: the safety floor is separate and cannot be interpolated. Falsification: tested the boundary levels conceptually (0, 10, and midpoints); clamping a parameter below a floor is impossible because floors are not dial fields. An out-of-range level is rejected.

## mwn

* A: sparse adjacency lists with local common-neighbor Ricci proxy and bounded cycle walks.
* B: dense matrix algebra with exact spectral and Ollivier transport calculations.

Chosen A: memory graphs are sparse and must audit in time proportional to stored edges. Falsification: an empty graph, a one-edge graph, and a two-node cycle all return finite signals; bounded cycle enumeration prevents an accidental exponential walk.

## lempo

* A: append-only virtual bonds containing typed operators and audit records.
* B: put telemetry on the physical prompt as serialized metadata.

Chosen A: only a compact bond handle enters prompt-facing code. Falsification: budget accounting only accepts prompt text and never serializes bond records; telemetry can grow without changing physical token count.

## aegis/compiler

* A: a typed predicate-template compiler emitting deterministic Dafny and SMT-LIB.
* B: invoke an external LLM and solver for every proposal.

Chosen A for the core: it is reproducible and fail-closed when a template is unsupported. External compilers can be adapters later. Falsification: empty, unknown, and malformed candidates are rejected; round-trip text is generated from the same normalized AST, so drift is observable.

## counterexample/judge

* A: deterministic mutation operators with explicit witnesses and small diagnostic records.
* B: an unconstrained adversarial model branch.

Chosen A: it is testable without network or model availability and makes every witness inspectable. Falsification: an ordering candidate is attacked with an inversion and produces a concrete violating action; a safe action produces no witness.

## evolve

* A: explicit enum state machine with guarded transitions and promotion assertions.
* B: implicit status strings managed by the runner.

Chosen A: illegal transitions and zero-witness promotion become local errors. Falsification: promotion with zero witnesses raises, and false-positive rates above 15%/30% cause the required demotions and a new version hash.

## harness

* A: a small runner wiring observe, hypothesize, formalize, sandbox, promote, monitor, and gate.
* B: a background service with hidden queues and eventual consistency.

Chosen A for the reference harness: a trace is deterministic and can be read as an audit artifact. Falsification: the AC-8 scenario runs entirely in memory and the later unsafe action is blocked by the same CommitGate used by normal callers.

## Review boundary

The acceptance values involving latency, 10,000-step soak tests, 50 semantic pairs, and 10,000-node timing are measurement bars, not claims made by this source tree. The tests exercise the invariants and bounded algorithms; a deployment benchmark must collect hardware-specific evidence before declaring those bars met.
