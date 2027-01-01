"""Staged, regularized recursive self-improvement (RSI) of the memory pool.

The harness improves itself only through *memory*, never by rewriting its own
code or weights. Each accepted agent run proposes abstractions; they move
through a gate:

    propose ──> staged ──(support >= k, LCB(utility) >= p, validator ok)──> active
                  │                                                         │
                  └─(TTL expired, support < k)──> retired <──(UCB < r, or capacity)

Regularizers (why it cannot run away):
  * staging        — nothing a single run proposes is ever recalled until k
                     independent runs reinforce it
  * decay (γ)      — evidence shrinks toward the Beta prior each step, so stale
                     wins must be re-earned (L2 shrinkage on utility)
  * capacity       — active set is bounded; the weakest by LCB x recency leave
  * lower/upper confidence bounds — promotion needs evidence, retirement too
  * append-only ledger + rollback(ts) — every transition is auditable/reversible

Adaptive forgetting: `gamma_fn(γ)` may replace the fixed decay each step. The harness passes the
metabolism's variable forgetting factor (kgirl.harness.metabolism), so evidence fades faster while
outcomes keep surprising the harness's own world model, and at the policy rate when they do not.

Confidence levels: gate/ledger/decay mechanics are Level 0 (standard bandit and
cache-admission engineering). That curated memories make a small local model
solve *your* tasks better is Level 2 — measure it with `soup stats` over time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from ..util import now
from .pool import KINDS, Fragment, Soup

# Active-slot caps, one per kind, in ONE table. A single shared cap of 256 let a flood of one kind (episodes, say)
# push out the others; now each kind only competes with itself.
DEFAULT_KIND_CAPS: dict[str, int] = {
    "fact": 256, "abstraction": 128, "trajectory": 96, "preference": 64, "antipattern": 64,
    "note": 128, "skill": 64, "episode": 128, "exemplar": 96,
}
assert set(DEFAULT_KIND_CAPS) == set(KINDS)


@dataclass(frozen=True)
class CurationPolicy:
    min_support: int = 2
    promote_lcb: float = 0.45       # z=-1 lower bound on utility needed to go live
    retire_ucb: float = 0.30        # z=+1 upper bound below which an active fragment is retired
    min_evidence_retire: float = 4.0
    kind_caps: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_KIND_CAPS))  # active slots per kind
    capacity: int | None = None     # optional extra cap over ALL kinds together (off by default)
    gamma: float = 0.97
    dedupe_jaccard: float = 0.55
    staged_ttl_days: float = 45.0
    manual_sources: tuple[str, ...] = ("mcp", "forge", "consolidation", "evolve_link")  # model, forge, merge, evolve: a person promotes
    pinned_tags: tuple[str, ...] = ("profile",)         # never evicted for capacity (the user's own profile notes)


@dataclass
class CurationReport:
    promoted: list[int] = field(default_factory=list)
    retired: list[int] = field(default_factory=list)
    expired: list[int] = field(default_factory=list)
    gamma: float | None = None

    def __bool__(self) -> bool:
        return bool(self.promoted or self.retired or self.expired)


Validator = Callable[[Fragment], bool]


class Curator:
    def __init__(self, soup: Soup, policy: CurationPolicy | None = None, validator: Validator | None = None,
                 gamma_fn: Callable[[float], float] | None = None):
        self.soup = soup
        self.policy = policy or CurationPolicy()
        self.validator = validator
        self.gamma_fn = gamma_fn

    def propose(self, text: str, kind: str = "abstraction", tags: str = "", source: str = "", scope: str = "*",
                data: str | None = None) -> tuple[int, str]:
        """Stage a candidate, or reinforce a near-duplicate that already exists."""
        for frag, sim in self.soup.similar(text, kind=kind, limit=8):
            if sim >= self.policy.dedupe_jaccard and frag.scope in ("*", scope):
                self.soup.reinforce(frag.id, detail=f"near-dup {sim:.2f} from {source}")
                self.soup.credit([frag.id], success=True)
                return frag.id, "reinforced"
        fid = self.soup.add(text, kind=kind, tags=tags, source=source, scope=scope, status="staged", data=data)
        self.soup.credit([fid], success=True)  # born from a verified success: that is its first evidence
        return fid, "staged"

    def step(self) -> CurationReport:
        p = self.policy
        rep = CurationReport()
        gamma = p.gamma if self.gamma_fn is None else min(1.0, max(0.0, float(self.gamma_fn(p.gamma))))
        self.soup.decay(gamma)
        rep.gamma = gamma
        t = now()
        for f in self.soup.all(status="staged"):
            auto = f.source not in p.manual_sources
            if auto and f.support >= p.min_support and f.bound(-1.0) >= p.promote_lcb \
                    and (self.validator is None or self.validator(f)):
                self.soup.set_status(f.id, "active", f"promote support={f.support} lcb={f.bound(-1):.2f}")
                rep.promoted.append(f.id)
            elif t - (f.created or t) > p.staged_ttl_days * 86400 and (not auto or f.support < p.min_support):
                self.soup.set_status(f.id, "retired", "staged ttl expired")
                rep.expired.append(f.id)
        active = self.soup.all(status="active")
        for f in active:
            if f.evidence >= p.min_evidence_retire and f.bound(1.0) < p.retire_ucb:
                self.soup.set_status(f.id, "retired", f"ucb={f.bound(1):.2f} < {p.retire_ucb}")
                rep.retired.append(f.id)
        active = [f for f in active if f.id not in rep.retired]
        for f in self.capacity_victims(active, t):
            self.soup.set_status(f.id, "retired", "capacity")
            rep.retired.append(f.id)
        return rep

    def capacity_victims(self, active: list[Fragment], t: float | None = None) -> list[Fragment]:
        """The active fragments that capacity would retire: per kind (and over all kinds when `capacity` is set),
        the weakest by lower bound x recency. Pure: nothing is written, so a dry run can ask it too."""
        p = self.policy
        t = now() if t is None else t
        half = self.soup.half_life or 1.0

        def pinned(f: Fragment) -> bool:
            return any(tag.strip() in p.pinned_tags for tag in f.tags.split(","))

        def keep_score(f: Fragment) -> float:
            # recency is the last time the fragment took part in a scored outcome, NOT last_used: every recall bumps
            # last_used, so merely being retrieved would keep a fragment alive forever.
            age = t - (f.last_credited or f.created or t)
            return f.bound(-1.0) * (0.5 ** (age / half)) + (1.0 if f.kind == "preference" else 0.0)

        out: list[Fragment] = []

        def evict(group: list[Fragment], cap: int) -> None:
            excess = len(group) - max(0, cap)
            if excess > 0:
                out.extend(sorted((f for f in group if not pinned(f)), key=lambda f: (keep_score(f), f.id))[:excess])

        for kind in KINDS:
            evict([f for f in active if f.kind == kind], int(p.kind_caps.get(kind, 256)))
        if p.capacity is not None:
            gone = {f.id for f in out}
            evict([f for f in active if f.id not in gone], int(p.capacity))
        return out

    def rollback(self, since: float) -> int:
        """Undo status transitions and restore their recorded evidence snapshots."""
        n = 0
        for row in self.soup.ledger(since=since, limit=100000):
            if row["op"] != "status" or row["fragment_id"] is None or not row["before"]:
                continue
            snapshot = {}
            try:
                decoded = json.loads(row["detail"] or "")
                if isinstance(decoded, dict):
                    snapshot = decoded
            except (TypeError, ValueError):
                pass
            self.soup.set_status(row["fragment_id"], row["before"], f"rollback of seq {row['seq']}")
            if snapshot and {k for k in ("support", "wins", "losses") if k in snapshot}:
                with self.soup._lock, self.soup.db:
                    self.soup.db.execute(
                        "UPDATE fragments SET support=?, wins=?, losses=? WHERE id=?",
                        (int(snapshot.get("support", 1)), float(snapshot.get("wins", 0.0)),
                         float(snapshot.get("losses", 0.0)), int(row["fragment_id"])),
                    )
            n += 1
        return n
