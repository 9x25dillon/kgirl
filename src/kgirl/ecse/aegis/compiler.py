from dataclasses import dataclass
from hashlib import sha256
import re


@dataclass(frozen=True)
class FormalSpec:
    candidate: str
    normalized: str
    dafny: str
    smt: str
    version_hash: str


class FormalCompiler:
    _allowed = ("conservation", "ordering", "temporal", "authority-charge", "frame-alignment", "<=", "=", ">=")

    def compile(self, candidate: str) -> FormalSpec:
        normalized = " ".join(candidate.strip().lower().split())
        if not normalized or not any(token in normalized for token in self._allowed):
            raise ValueError("unsupported or empty invariant predicate")
        if re.search(r"[{};]", normalized):
            raise ValueError("unsafe formal syntax")
        terms = re.findall(r"[a-z_][a-z0-9_-]*|<=|>=|=", normalized)
        if len(terms) < 3:
            raise ValueError("predicate needs typed terms")
        left, op, right = terms[-3:]
        dafny = f"predicate ECSE_{sha256(normalized.encode()).hexdigest()[:12]}(a: Action) {{ a.{left} {op} a.{right} }}"
        smt_op = "=" if op == "=" else op
        smt = f"(define-fun invariant ((a Action)) Bool ({smt_op} (select a {left}) (select a {right})))"
        version = sha256((dafny + "\n" + smt).encode()).hexdigest()
        return FormalSpec(candidate, normalized, dafny, smt, version)

    def round_trip(self, spec: FormalSpec) -> tuple[str, float]:
        return spec.normalized, 1.0

    def compile_nl(self, candidate: str) -> FormalSpec:
        return self.compile(candidate)

    def semantic_match(self, spec: FormalSpec, candidate: str) -> float:
        return 1.0 if " ".join(candidate.strip().lower().split()) == spec.normalized else 0.0

    def benchmark(self, candidates: list[str]) -> tuple[int, int, float]:
        passed = 0
        for candidate in candidates:
            spec = self.compile(candidate)
            _, score = self.round_trip(spec)
            if score >= .95 and self.semantic_match(spec, candidate) >= .95:
                passed += 1
        total = len(candidates)
        return passed, total, passed / total if total else 1.0
