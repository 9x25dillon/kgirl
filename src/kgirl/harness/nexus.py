"""Nexus: unified convenience, trajectory continuity, intuitive reasoning, and gated self-learning.

Brings kgirl's local subsystems together behind one ergonomic cockpit (`kgirl nexus` / `kgirl_nexus`):

  1. Trajectory Continuity (`inspect_trajectories`, `checkpoint_trajectories`):
     Audits and snapshots local machine state in `$KGIRL_HOME` (`soup.db`, `conversations.db`,
     `agent_service/journal.db`, `life.json`, and optional `runs/tauls/lifecycle` generations) using
     online SQLite backups and SHA-256 manifests without mutating live trajectories.

  2. Dual-Process Intuitive Reasoning (`reason`):
     Combines System-1 `Intuition` routines learned from verified trajectories, recalled `Soup`
     habits/skills/antipatterns, ~3 ms `LiveOverlay` worktree symbol resolution, and cross-repo
     `blast_radius` into a single grounded action plan. Routes confident repeat patterns through
     zero-LLM System-1 proposals and escalates novel or surprising goals to System-2 (`Mind`,
     `CodingService`, `HELIX`, or `Jev`).

  3. Monotone Self-Learning (`learn`):
     Self-learning gated strictly on *improving, enhancing, and upgrading*:
       - ENHANCE: consolidates episodic memory and habits (`mind.evolve` / `Curator.step` + `skills.forge`),
         enforcing zero unreviewed leakage (`manual_sources` stay `staged`) and rolling back via
         `Curator.rollback` if active utility health regresses.
       - IMPROVE: audits recent workspace edits with zero-LLM `risk_gate` checks (`test_file_edit`,
         `deleted_guard`, `emptied_function`, `broad_except`, `large_deletion`, `literal_special_case`,
         `syntax_error`) and updates Beta-posterior fragment utility (`Soup.credit`) from verified outcomes.
       - UPGRADE: hooks into `tauls.session_evolve` (control-arm capacity morph, spectral `MatrixLinear`
         packing, cumulative shrink budget, atomic symlink promotion) and `temper.gate` (`G0-G4` statistical
         power & swap readiness).

No PRNG (`random` / `np.random`) and no local-LLM-as-reviewer are used anywhere in this module.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .agent_service.risk_gate import changes_by_path, risk_flags
from .agent_service.workspaces import JournalStore
from .atlas import blast_radius
from .atlas.overlay import LiveOverlay
from .jev.intuition import Intuition, choose_action, goal_similarity
from .skills import MIN_SUPPORT, MIN_UTILITY, forge
from .util import harness_home, inline, now

_IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_.]*\b")
_STOP_WORDS = frozenset(
    "a an and are as at be by check code create do edit file fix for from function how "
    "in into is it make method module of on or path refactor run show test tests the "
    "this to update use verify when with write".split()
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sqlite_backup(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=10.0)
    try:
        dst_conn = sqlite3.connect(str(dst), timeout=10.0)
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()


def _extract_candidate_symbols(goal: str, limit: int = 6) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in _IDENT.findall(goal or ""):
        tok = raw.strip(".")
        if len(tok) < 3 or tok.lower() in _STOP_WORDS:
            continue
        # Prefer snake_case, CamelCase, dotted qualnames, or explicit .py stems
        is_code_like = (
            "_" in tok
            or "." in tok
            or (any(c.isupper() for c in tok[1:]) and any(c.islower() for c in tok))
        )
        if is_code_like and tok not in seen:
            seen.add(tok)
            out.append(tok)
    if len(out) < limit:
        for raw in _IDENT.findall(goal or ""):
            tok = raw.strip(".")
            if len(tok) >= 4 and tok.lower() not in _STOP_WORDS and tok not in seen:
                seen.add(tok)
                out.append(tok)
                if len(out) >= limit:
                    break
    return out[:limit]


@dataclass
class TrajectorySummary:
    home: str
    soup_counts: dict[str, dict[str, Any]]
    active_trajectories: int
    staged_trajectories: int
    intuition_routines: int
    mean_routine_utility: float
    forged_skills_active: int
    forged_skills_staged: int
    ledger_entries: int
    conversations: int
    unreflected_conversations: int
    approved_sft_exchanges: int
    journal_active_edits: int
    journal_staged_patches: int
    metabolism: dict[str, Any] | None
    tauls_lifecycle: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render(self) -> str:
        lines = [
            f"Nexus Trajectory Continuity — {self.home}",
            f"  trajectories : {self.active_trajectories} active (System-1 routines: {self.intuition_routines}, "
            f"mean u={self.mean_routine_utility:.3f}) · {self.staged_trajectories} staged awaiting review",
            f"  forged skills: {self.forged_skills_active} active · {self.forged_skills_staged} staged · "
            f"Soup ledger={self.ledger_entries} events",
            f"  conversations: {self.conversations} total · {self.unreflected_conversations} pending reflection · "
            f"{self.approved_sft_exchanges} approved SFT exchanges",
            f"  undo journal : {self.journal_active_edits} reversible edit(s) · "
            f"{self.journal_staged_patches} staged patch(es)",
        ]
        if self.metabolism:
            st = self.metabolism.get("state") or {}
            plan = self.metabolism.get("swarm_plan") or {}
            lines.append(
                f"  metabolism   : F={st.get('F', 0.0):.2f} O={st.get('O', 0.0):.3f} "
                f"C={st.get('C', 0.0):.3f} R={st.get('R', 0.0):.3f} "
                f"C_eff={self.metabolism.get('C_eff', 0.0):.3f} · swarm N={plan.get('size', '?')}"
            )
        if self.tauls_lifecycle:
            tl = self.tauls_lifecycle
            lines.append(
                f"  tauls evolve : active={tl.get('active_target') or 'none'} · "
                f"generations={tl.get('generations', 0)} · weights_db={tl.get('weights_db', False)}"
            )
        return "\n".join(lines)


@dataclass
class IntuitivePlan:
    goal: str
    mode: str  # "system1_intuitive" | "system1_assisted" | "system2_deliberate"
    confidence: float
    best_similarity: float
    proposed_action: str | None
    matched_routines: list[dict[str, Any]] = field(default_factory=list)
    recalled_habits: list[dict[str, Any]] = field(default_factory=list)
    live_symbols: list[dict[str, Any]] = field(default_factory=list)
    blast_summary: dict[str, Any] | None = None
    memory_coherence: dict[str, Any] | None = None
    research_trajectories: list[dict[str, Any]] = field(default_factory=list)
    dead_end_warnings: list[str] = field(default_factory=list)
    recommended_command: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render(self) -> str:
        badge = {
            "system1_intuitive": "SYSTEM-1 INTUITIVE (fast routine match; zero-LLM proposal, System-2 fallback on surprise)",
            "system1_assisted": "SYSTEM-1 ASSISTED (partial precedent + recalled habits feeding System-2)",
            "system2_deliberate": "SYSTEM-2 DELIBERATE (novel goal; grounded workspace + staged trajectory capture)",
        }.get(self.mode, self.mode)
        lines = [
            f"Nexus Intuitive Reasoning — {inline(self.goal, 140)}",
            f"  route      : {badge}",
            f"  confidence : {self.confidence:.3f} (best goal similarity {self.best_similarity:.3f})",
        ]
        if self.proposed_action:
            lines.append(f"  next step  : {self.proposed_action}")
        if self.matched_routines:
            lines.append("  precedents :")
            for r in self.matched_routines[:3]:
                lines.append(
                    f"    • #{r['fragment_id']} sim={r['similarity']:.2f} support={r['support']} "
                    f"u={r['utility']:.2f}: {r['shape']}"
                )
        if self.live_symbols:
            lines.append("  symbols    :")
            for s in self.live_symbols[:6]:
                tag = "live-disk" if s.get("live") else "indexed"
                lines.append(
                    f"    • {s['path']}:{s['line']} [{s['kind']}, {tag}] {s['qualname']}"
                )
        if self.blast_summary and self.blast_summary.get("dependents", 0) > 0:
            bs = self.blast_summary
            lines.append(
                f"  blast      : {bs['target']} -> {bs['dependents']} dependent(s) across "
                f"{bs['repos']} repo(s): {', '.join(bs['sample'][:5])}"
            )
        if self.recalled_habits:
            lines.append("  memory     :")
            for h in self.recalled_habits[:5]:
                lines.append(
                    f"    • ({h['kind']}#{h['id']} u={h['utility']:.2f}) {inline(h['text'], 110)}"
                )
        if self.memory_coherence:
            mc = self.memory_coherence
            gate_lbl = "ACCEPT" if mc.get("accept") else "FLAG"
            lines.append(
                f"  coherence  : EFL Kuramoto={mc.get('kuramoto', 0.0):.3f} · "
                f"spectral={mc.get('spectral', 0.0):.3f} ({mc.get('n_vectors', 0)} vectors · gate={gate_lbl})"
            )
        if self.research_trajectories:
            lines.append("  research   :")
            for tr in self.research_trajectories[:3]:
                lines.append(
                    f"    • [{tr['id']}] {tr['name']} ({tr['evidence_level']}) — {tr['package_or_doc']}"
                )
        if self.dead_end_warnings:
            lines.append("  dead ends  :")
            for dw in self.dead_end_warnings[:3]:
                lines.append(f"    ! {inline(dw, 120)}")
        if self.recommended_command:
            lines.append(f"  convenience: {self.recommended_command}")
        for note in self.notes:
            lines.append(f"  note       : {note}")
        return "\n".join(lines)


@dataclass
class GateResult:
    tier: str  # "enhance" | "improve" | "upgrade"
    verdict: str  # "KEPT" | "PREVIEW" | "HELD" | "ROLLED_BACK" | "FLAGGED"
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class SelfLearningReport:
    dry_run: bool
    gates: list[GateResult] = field(default_factory=list)
    unreviewed_leakage: int = 0
    recommended_next: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "unreviewed_leakage": self.unreviewed_leakage,
            "gates": [asdict(g) for g in self.gates],
            "recommended_next": list(self.recommended_next),
        }

    def render(self) -> str:
        head = (
            "Nexus Self-Learning Cycle (DRY RUN — no state mutated)"
            if self.dry_run
            else "Nexus Self-Learning Cycle"
        )
        lines = [
            head,
            f"  unreviewed manual-source leakage: {self.unreviewed_leakage} (must be 0)",
        ]
        for g in self.gates:
            lines.append(f"  [{g.tier.upper():<7}] {g.verdict:<11} {g.summary}")
        if self.recommended_next:
            lines.append("  next upgrades:")
            for item in self.recommended_next:
                lines.append(f"    • {item}")
        return "\n".join(lines)


class Nexus:
    """Unified convenience, intuitive reasoning, and gated self-learning façade over `Assistant`."""

    def __init__(self, assistant, *, tauls_dir: str | Path | None = None):
        self.a = assistant
        self.home = Path(assistant.home)
        self.tauls_dir = (
            Path(tauls_dir).expanduser() if tauls_dir else Path("runs/tauls/lifecycle")
        )

    # ------------------------------------------------------------------ 1. Trajectory Continuity
    def inspect_trajectories(self) -> TrajectorySummary:
        soup = self.a.soup
        stats = soup.stats()
        active_trajs = soup.all(status="active", kind="trajectory")
        staged_trajs = soup.all(status="staged", kind="trajectory")
        intuition = Intuition.from_soup(soup)
        mean_u = (
            sum(r.utility for r in intuition.routines) / len(intuition.routines)
            if intuition.routines
            else 0.5
        )
        skills_active = len(soup.all(status="active", kind="skill"))
        skills_staged = len(soup.all(status="staged", kind="skill"))
        ledger_n = int(
            soup.db.execute("SELECT COUNT(*) AS n FROM ledger").fetchone()["n"]
        )

        conv_total = unreflected = approved_sft = 0
        conv_db = self.home / "conversations.db"
        if conv_db.is_file():
            from .mind.conversations import ConversationStore
            from .mind.evolve import iter_chat_sft

            store = ConversationStore(conv_db)
            try:
                convs = store.list(limit=10000)
                conv_total = len(convs)
                unreflected = sum(
                    1
                    for c in convs
                    if store.turns(c.id, since_id=c.reflected_turn, roles=("user",))
                )
                approved_sft = sum(1 for _ in iter_chat_sft(store))
            finally:
                store.close()

        active_edits = staged_patches = 0
        journal_path = self.home / "agent_service" / "journal.db"
        if journal_path.is_file():
            js = JournalStore(journal_path)
            try:
                active_edits = sum(
                    1 for c in js.recent_changes(limit=10000) if c.undone_at is None
                )
                staged_patches = len(js.pending_patches(limit=1000))
            finally:
                js.close()

        metab = (
            self.a.metabolism.vitals()
            if getattr(self.a, "metabolism", None) is not None
            else None
        )

        tauls_info: dict[str, Any] | None = None
        if self.tauls_dir.exists():
            active_link = self.tauls_dir / "active"
            gens_dir = self.tauls_dir / "generations"
            gens = (
                sorted(p.name for p in gens_dir.iterdir() if p.is_dir())
                if gens_dir.is_dir()
                else []
            )
            target = None
            if active_link.is_symlink() or active_link.exists():
                try:
                    target = str(
                        active_link.resolve().relative_to(self.tauls_dir.resolve())
                    )
                except ValueError:
                    target = str(active_link.resolve())
            tauls_info = {
                "state_dir": str(self.tauls_dir),
                "active_target": target,
                "generations": len(gens),
                "weights_db": (self.tauls_dir / "weights.db").is_file(),
            }

        return TrajectorySummary(
            home=str(self.home),
            soup_counts=stats,
            active_trajectories=len(active_trajs),
            staged_trajectories=len(staged_trajs),
            intuition_routines=len(intuition.routines),
            mean_routine_utility=round(mean_u, 4),
            forged_skills_active=skills_active,
            forged_skills_staged=skills_staged,
            ledger_entries=ledger_n,
            conversations=conv_total,
            unreflected_conversations=unreflected,
            approved_sft_exchanges=approved_sft,
            journal_active_edits=active_edits,
            journal_staged_patches=staged_patches,
            metabolism=metab,
            tauls_lifecycle=tauls_info,
        )

    def checkpoint_trajectories(
        self, out_dir: str | Path | None = None
    ) -> dict[str, Any]:
        """Create an atomic, online-SQLite-safe backup snapshot of local trajectory stores."""
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        dest = (
            Path(out_dir).expanduser().resolve()
            if out_dir
            else (self.home / "checkpoints" / f"trajectories-{stamp}").resolve()
        )
        dest.mkdir(parents=True, exist_ok=True)
        copied: dict[str, dict[str, Any]] = {}

        sqlite_targets = (
            ("soup.db", self.home / "soup.db"),
            ("conversations.db", self.home / "conversations.db"),
            ("agent_service/journal.db", self.home / "agent_service" / "journal.db"),
            ("helix.db", self.home / "helix.db"),
            ("holo.db", self.home / "holo.db"),
            ("vessel/matrix.db", self.home / "vessel" / "matrix.db"),
            ("console_jobs.db", self.home / "console_jobs.db"),
        )
        for rel, src in sqlite_targets:
            if src.is_file():
                target = dest / rel
                _sqlite_backup(src, target)
                copied[rel] = {
                    "bytes": target.stat().st_size,
                    "sha256": _sha256_file(target),
                }

        json_targets = (("life.json", self.home / "life.json"),)
        for rel, src in json_targets:
            if src.is_file():
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
                copied[rel] = {
                    "bytes": target.stat().st_size,
                    "sha256": _sha256_file(target),
                }

        manifest = {
            "created_at": now(),
            "source_home": str(self.home),
            "checkpoint_dir": str(dest),
            "files": copied,
            "summary": self.inspect_trajectories().to_dict(),
        }
        manifest_path = dest / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8",
        )
        return manifest

    # ------------------------------------------------------------------ 2. Intuitive Reasoning
    def reason(
        self,
        goal: str,
        *,
        workspace: str | Path | None = None,
        repo: str | None = None,
        done_steps: list[tuple[str, str]] | None = None,
        threshold: float = 0.60,
        budget_tokens: int = 500,
    ) -> IntuitivePlan:
        """Synthesize a System-1 / System-2 reasoning plan grounded in trajectories, memory, and live code."""
        scope = repo
        if scope is None and workspace is not None:
            ws_resolved = Path(workspace).expanduser().resolve()
            for r in self.a.atlas.repos():
                if Path(r["root"]).resolve() == ws_resolved:
                    scope = r["name"]
                    break
            if scope is None and any(
                r["name"] == "kgirl" for r in self.a.atlas.repos()
            ):
                if (ws_resolved / "src" / "kgirl").is_dir():
                    scope = "kgirl"

        intuition = Intuition.from_soup(self.a.soup, scope=scope, threshold=threshold)
        done = list(done_steps or [])

        scored_routines: list[tuple[float, float, Any]] = []
        for r in intuition.routines:
            sim = goal_similarity(goal, r.goal)
            if sim <= 0.0:
                continue
            conf_r = min(0.99, sim * (1.0 - 0.5 ** (r.support + 1)) * (0.5 + r.utility))
            scored_routines.append((conf_r, sim, r))
        scored_routines.sort(
            key=lambda item: (-item[0], -item[1], -(item[2].fragment_id or 0))
        )

        best_sim = max((sim for _, sim, _ in scored_routines), default=0.0)
        # Combine confidence across prefix-compatible routines exceeding min_similarity
        action_votes: dict[str, list[float]] = {}
        for conf_r, sim, r in scored_routines:
            if sim < intuition.min_similarity or len(r.steps) <= len(done):
                continue
            if [(s.op, s.key) for s in r.steps[: len(done)]] != done:
                continue
            nxt = r.steps[len(done)]
            step_desc = f"{nxt.op} {nxt.key}".strip()
            if nxt.arg and not nxt.key:
                step_desc = f"{nxt.op} :: {nxt.arg}"
            action_votes.setdefault(step_desc, []).append(conf_r)

        proposed_action, combined_conf = choose_action(action_votes)

        matched_dicts = [
            {
                "fragment_id": r.fragment_id,
                "goal": r.goal,
                "similarity": round(sim, 3),
                "confidence": round(conf_r, 3),
                "support": r.support,
                "utility": round(r.utility, 3),
                "shape": " -> ".join(
                    f"{s.op}({s.key})" if s.key else s.op for s in r.steps
                ),
            }
            for conf_r, sim, r in scored_routines[:5]
        ]

        recalled = self.a.soup.recall(
            goal,
            budget_tokens=budget_tokens,
            kinds=("skill", "preference", "antipattern", "abstraction", "fact"),
            scope=scope,
            fallback=False,
        )
        recalled_list = [
            {"id": f.id, "kind": f.kind, "utility": round(f.utility, 3), "text": f.text}
            for f in recalled.fragments
        ]

        # Live symbol resolution via LiveOverlay (when workspace given) or Atlas search
        cand_tokens = _extract_candidate_symbols(goal)
        live_syms: list[dict[str, Any]] = []
        if workspace is not None and Path(workspace).expanduser().is_dir():
            ov = LiveOverlay(self.a.atlas, scope, workspace)
            ov.refresh()
            seen_sym: set[tuple[str, int, str]] = set()
            for tok in cand_tokens:
                for hit in ov.lookup(tok, limit=4):
                    key = (hit.path, hit.line, hit.qualname)
                    if key not in seen_sym:
                        seen_sym.add(key)
                        live_syms.append(
                            {
                                "path": hit.path,
                                "line": hit.line,
                                "kind": hit.kind,
                                "qualname": hit.qualname,
                                "live": hit.live,
                            }
                        )
        if not live_syms and cand_tokens:
            for h in self.a.atlas.search(
                " ".join(cand_tokens[:4]), limit=6, repo=scope
            ):
                live_syms.append(
                    {
                        "path": h.path,
                        "line": h.line,
                        "kind": h.kind,
                        "qualname": h.qualname,
                        "live": False,
                    }
                )

        blast_info: dict[str, Any] | None = None
        blast_target = (
            live_syms[0]["path"]
            if live_syms
            else (cand_tokens[0] if cand_tokens else None)
        )
        if blast_target:
            try:
                rep = blast_radius(self.a.atlas, blast_target, max_depth=2)
                blast_info = {
                    "target": blast_target,
                    "dependents": len(rep.impacts),
                    "repos": len(rep.by_repo),
                    "sample": [f"{imp.repo}:{imp.path}" for imp in rep.impacts[:6]],
                }
            except Exception:
                blast_info = None

        has_skill = any(h["kind"] == "skill" for h in recalled_list)
        if combined_conf >= threshold and proposed_action is not None:
            mode = "system1_intuitive"
        elif best_sim >= intuition.min_similarity or has_skill:
            mode = "system1_assisted"
        else:
            mode = "system2_deliberate"

        ws_flag = f" -w {shlex.quote(str(workspace))}" if workspace else ""
        q_goal = shlex.quote(inline(goal, 120))
        if mode == "system1_intuitive":
            rec_cmd = f"kgirl agent code {q_goal}{ws_flag}"
        elif mode == "system1_assisted":
            rec_cmd = f"kgirl agent code {q_goal}{ws_flag}"
        else:
            rec_cmd = f"kgirl agent code {q_goal}{ws_flag}"

        notes: list[str] = [
            "Confidence is a replay heuristic, not a measured probability of success."
        ]
        if len(action_votes) > 1:
            notes.append(
                "Matching routines disagree on the next action; confidence is discounted for that conflict."
            )
        if blast_info and blast_info["dependents"] >= 10:
            notes.append(
                f"high blast radius ({blast_info['dependents']} dependents): stage first (`--stage` / `apply=false`) and read the unified diff."
            )
        if any(h["kind"] == "antipattern" for h in recalled_list):
            notes.append(
                "recalled antipatterns apply to this goal — check memory lines above before editing."
            )

        mem_coherence: dict[str, Any] | None = None
        if len(recalled_list) >= 2:
            try:
                import numpy as np
                from ..efl.coherence import (
                    coherence_gate,
                    kuramoto_coherence,
                    spectral_coherence,
                )

                vec_map = self.a.soup.vectors([h["id"] for h in recalled_list])
                if len(vec_map) >= 2:
                    mat = np.asarray(list(vec_map.values()), dtype=np.float64)
                    kc = float(kuramoto_coherence(mat, sign_aware=True))
                    sc = float(spectral_coherence(mat))
                    gate = coherence_gate(
                        mat,
                        boundary_energy=0.0,
                        tau_hi=0.50,
                        e_safe=0.30,
                        sign_aware=True,
                    )
                    mem_coherence = {
                        "n_vectors": len(vec_map),
                        "kuramoto": round(kc, 4),
                        "spectral": round(sc, 4),
                        "accept": bool(gate.get("accept")),
                    }
                    if not mem_coherence["accept"]:
                        notes.append(
                            f"recalled Soup fragments have low EFL phase coherence ({kc:.2f}) — check for conflicting memories."
                        )
            except Exception:
                mem_coherence = None

        research_hits: list[dict[str, Any]] = []
        dead_end_hits: list[str] = []
        try:
            from ..efl.trajectories import DEAD_ENDS, query_trajectories

            goal_words = {
                w.lower()
                for w in _IDENT.findall(goal or "")
                if len(w) >= 3 and w.lower() not in _STOP_WORDS
            }
            if goal_words:
                for rec in query_trajectories(goal)[:3]:
                    research_hits.append(
                        {
                            "id": rec.id,
                            "name": rec.name,
                            "cluster": rec.cluster,
                            "evidence_level": rec.evidence_level,
                            "package_or_doc": rec.package_or_doc,
                        }
                    )
                for de in DEAD_ENDS:
                    de_words = {
                        w.lower()
                        for w in _IDENT.findall(de)
                        if len(w) >= 4 and w.lower() not in _STOP_WORDS
                    }
                    if len(goal_words & de_words) >= 2:
                        dead_end_hits.append(de)
        except Exception:
            research_hits = []
            dead_end_hits = []
        if dead_end_hits:
            notes.append(
                "goal overlaps documented dead end(s) — review before retrying without new evidence."
            )

        return IntuitivePlan(
            goal=goal,
            mode=mode,
            confidence=round(combined_conf, 4),
            best_similarity=round(best_sim, 4),
            proposed_action=proposed_action,
            matched_routines=matched_dicts,
            recalled_habits=recalled_list,
            live_symbols=live_syms[:8],
            blast_summary=blast_info,
            memory_coherence=mem_coherence,
            research_trajectories=research_hits,
            dead_end_warnings=dead_end_hits[:3],
            recommended_command=rec_cmd,
            notes=notes,
        )

    # ------------------------------------------------------------------ 3. Monotone Self-Learning
    def learn(
        self,
        *,
        dry_run: bool = False,
        offline: bool = True,
        dataset: str | Path | None = None,
        credit_ids: list[int] | None = None,
        credit_win: bool | None = None,
        evolve_llm: bool = False,
        tauls_preset: str = "tiny",
    ) -> SelfLearningReport:
        """Run the Enhance -> Improve -> Upgrade self-learning loop.

        Every stage is monotone-gated:
          - `dry_run=True` previews every gate without mutating Soup, files, or weights.
          - Unreviewed `manual_sources` fragments are verified to stay `staged` (0 leakage).
          - If curation ever drops mean active utility below baseline by > 0.05, `Curator.rollback`
            reverts the status transitions immediately.
        """
        soup = self.a.soup
        curator = self.a.curator
        report = SelfLearningReport(dry_run=dry_run)

        # ---- Gate 2 first when explicit outcome feedback is supplied, so Gate 1 curates updated utilities ----
        journal_path = self.home / "agent_service" / "journal.db"
        flagged_edits: list[dict[str, Any]] = []
        audited_workspaces = 0
        if journal_path.is_file():
            js = JournalStore(journal_path)
            try:
                recent = [c for c in js.recent_changes(limit=50) if c.undone_at is None]
                by_ws: dict[str, list[Any]] = {}
                for ch in recent:
                    by_ws.setdefault(ch.workspace, []).append(ch)
                audited_workspaces = len(by_ws)
                for ws, chs in by_ws.items():
                    # chronological order for first-before / last-after collapse
                    ordered = sorted(chs, key=lambda c: c.id)
                    collapsed = {
                        c_path: (rec_before, rec_after)
                        for c_path, (rec_before, rec_after) in changes_by_path(
                            [
                                type(
                                    "C",
                                    (),
                                    {
                                        "path": c.rel_path,
                                        "before": c.before_text,
                                        "after": c.after_text,
                                    },
                                )()
                                for c in ordered
                            ]
                        ).items()
                    }
                    flags = risk_flags(collapsed)
                    if flags:
                        flagged_edits.append({"workspace": ws, "flags": flags})
            finally:
                js.close()

        credited_count = 0
        if credit_ids and credit_win is not None:
            valid_ids = [
                int(fid) for fid in credit_ids if soup.get(int(fid)) is not None
            ]
            if valid_ids and not dry_run:
                # Refuse to reinforce positive credit while workspace diffs carry unreviewed cheat flags
                if credit_win and flagged_edits:
                    report.gates.append(
                        GateResult(
                            tier="improve",
                            verdict="FLAGGED",
                            summary=f"refused positive credit on {len(valid_ids)} fragment(s): active workspace edits triggered risk flags",
                            metrics={"flagged": flagged_edits},
                        )
                    )
                else:
                    soup.credit(valid_ids, success=bool(credit_win))
                    credited_count = len(valid_ids)

        if not any(g.tier == "improve" for g in report.gates):
            if flagged_edits:
                imp_verdict = "FLAGGED"
                imp_summary = (
                    f"audited {audited_workspaces} workspace(s): {len(flagged_edits)} carried zero-LLM risk flags "
                    f"(read & undo before promoting trajectories)"
                )
            else:
                imp_verdict = "PREVIEW" if dry_run else "KEPT"
                imp_summary = (
                    f"audited {audited_workspaces} workspace(s) cleanly (0 risk flags)"
                    + (
                        f"; credited {credited_count} fragment(s)"
                        if credited_count
                        else ""
                    )
                )
            report.gates.append(
                GateResult(
                    tier="improve",
                    verdict=imp_verdict,
                    summary=imp_summary,
                    metrics={
                        "audited_workspaces": audited_workspaces,
                        "flagged_workspaces": len(flagged_edits),
                        "flagged_details": flagged_edits,
                        "credited": credited_count,
                    },
                )
            )

        # ---- Gate 1: ENHANCE (Memory, Habits, and Forged Skills) ----
        active_before = soup.all(status="active")
        mean_u_before = (
            sum(f.utility for f in active_before) / len(active_before)
            if active_before
            else 0.5
        )
        staged_manual_before = {
            f.id
            for f in soup.all(status="staged")
            if f.source in curator.policy.manual_sources
        }

        conv_db = self.home / "conversations.db"
        from .mind.conversations import ConversationStore
        from .mind.evolve import (
            evolve as run_mind_evolve,
            export_chat_sft,
            preview as preview_mind_evolve,
        )

        if dry_run:
            store = ConversationStore(conv_db)
            try:
                ev_rep = preview_mind_evolve(soup, curator, store, dataset=dataset)
            finally:
                store.close()
            report.gates.append(
                GateResult(
                    tier="enhance",
                    verdict="PREVIEW",
                    summary=(
                        f"would promote {len(ev_rep.promoted)}, retire {len(ev_rep.retired)}, "
                        f"expire {len(ev_rep.expired)}, reflect {len(ev_rep.reflected)} conversation(s)"
                    ),
                    metrics={
                        "would_promote": ev_rep.promoted,
                        "would_retire": ev_rep.retired,
                        "would_expire": ev_rep.expired,
                        "considering": ev_rep.considering,
                        "mean_utility_before": round(mean_u_before, 4),
                    },
                )
            )
        else:
            ts_before = now()
            if not offline:
                store = ConversationStore(conv_db)
                try:
                    from .mind import Mind

                    mind = Mind(self.a, store=store)
                    ev_rep = run_mind_evolve(
                        mind._llm_text,
                        soup,
                        curator,
                        store,
                        dataset=dataset,
                        forge_skills=True,
                    )
                finally:
                    store.close()
                promoted, retired, expired = (
                    ev_rep.promoted,
                    ev_rep.retired,
                    ev_rep.expired,
                )
                forged_names = ev_rep.skills
                dataset_info = ev_rep.dataset
            else:
                cur_rep = curator.step()
                promoted, retired, expired = (
                    cur_rep.promoted,
                    cur_rep.retired,
                    cur_rep.expired,
                )
                forged_names = [s.name for s in forge(soup, MIN_SUPPORT, MIN_UTILITY)]
                dataset_info = None
                if dataset:
                    store = ConversationStore(conv_db)
                    try:
                        dataset_info = (str(dataset), export_chat_sft(store, dataset))
                    finally:
                        store.close()

            # Check invariants: manual_sources must NEVER auto-promote, and active utility must not collapse
            active_after = soup.all(status="active")
            active_after_ids = {f.id for f in active_after}
            leaked = sorted(staged_manual_before & active_after_ids)
            report.unreviewed_leakage = len(leaked)
            mean_u_after = (
                sum(f.utility for f in active_after) / len(active_after)
                if active_after
                else mean_u_before
            )

            if leaked or (active_before and mean_u_after < mean_u_before - 0.05):
                rolled = curator.rollback(ts_before)
                report.gates.append(
                    GateResult(
                        tier="enhance",
                        verdict="ROLLED_BACK",
                        summary=(
                            f"rolled back {rolled} transition(s): "
                            + (
                                f"manual-source leakage={len(leaked)}"
                                if leaked
                                else f"utility dropped {mean_u_before:.3f}->{mean_u_after:.3f}"
                            )
                        ),
                        metrics={
                            "rolled_back": rolled,
                            "leakage": leaked,
                            "mean_utility_before": round(mean_u_before, 4),
                            "mean_utility_after": round(mean_u_after, 4),
                        },
                    )
                )
            else:
                enh_verdict = (
                    "KEPT"
                    if (promoted or retired or expired or forged_names or dataset_info)
                    else "HELD"
                )
                report.gates.append(
                    GateResult(
                        tier="enhance",
                        verdict=enh_verdict,
                        summary=(
                            f"promoted={len(promoted)} retired={len(retired)} expired={len(expired)} "
                            f"skills={len(forged_names)} · active utility {mean_u_before:.3f} -> {mean_u_after:.3f}"
                        ),
                        metrics={
                            "promoted": promoted,
                            "retired": retired,
                            "expired": expired,
                            "forged_skills": forged_names,
                            "dataset": dataset_info,
                            "mean_utility_before": round(mean_u_before, 4),
                            "mean_utility_after": round(mean_u_after, 4),
                        },
                    )
                )

        # ---- Gate 3: UPGRADE (TA-ULS Capacity/Weight Evolution & TEMPER Statistical Readiness) ----
        from ..temper.gate import GateConfig, minimum_detectable

        mde_219 = round(minimum_detectable(GateConfig.min_items), 4)
        mde_200 = round(minimum_detectable(200), 4)
        active_trajs_now = len(soup.all(status="active", kind="trajectory"))
        staged_trajs_now = len(soup.all(status="staged", kind="trajectory"))

        if evolve_llm:
            from ..tauls.session_evolve import SessionEvolveConfig, run_session_evolve

            store = ConversationStore(conv_db)
            try:
                cfg = SessionEvolveConfig(
                    state_dir=str(self.tauls_dir),
                    preset=tauls_preset,
                    dry_run=dry_run,
                )
                ev_llm = run_session_evolve(cfg, soup=soup, store=store).to_dict()
            finally:
                store.close()
            upg_verdict = (
                "PREVIEW" if dry_run else ("KEPT" if ev_llm.get("promoted") else "HELD")
            )
            report.gates.append(
                GateResult(
                    tier="upgrade",
                    verdict=upg_verdict,
                    summary=(
                        f"tauls gen #{ev_llm.get('generation', 0)} ({tauls_preset}): "
                        f"morph={ev_llm.get('morph', {}).get('action', 'hold')} "
                        f"val_nll={ev_llm.get('baseline_nll')} -> {ev_llm.get('final_inference_nll')}"
                    ),
                    metrics={
                        "tauls": ev_llm,
                        "temper_suite_219_mde": mde_219,
                        "temper_suite_200_mde": mde_200,
                    },
                )
            )
        else:
            report.gates.append(
                GateResult(
                    tier="upgrade",
                    verdict="PREVIEW" if dry_run else "HELD",
                    summary=(
                        f"SFT trajectories ready: {active_trajs_now} active ({staged_trajs_now} staged) · "
                        f"TEMPER G0-G4 219-item exact-power MDE=+{mde_219:.3f} "
                        f"(pass --evolve-llm to run TA-ULS weight distillation)"
                    ),
                    metrics={
                        "active_trajectories": active_trajs_now,
                        "staged_trajectories": staged_trajs_now,
                        "temper_suite_219_mde": mde_219,
                        "temper_suite_200_mde": mde_200,
                    },
                )
            )

        # ---- 4. VERIFY: deterministic EFL v2.0 L0 + Holo provenance hash chains
        verify_issues: list[str] = []
        verify_metrics: dict[str, Any] = {}
        try:
            from ..efl.verify import run_all as efl_run_all

            efl_res = efl_run_all()
            efl_passed = sum(1 for r in efl_res if r.passed)
            verify_metrics["efl"] = {"passed": efl_passed, "total": len(efl_res)}
            if efl_passed != len(efl_res):
                verify_issues.append(f"EFL L0 {efl_passed}/{len(efl_res)}")
        except Exception as exc:
            verify_metrics["efl"] = {"error": str(exc)}
            verify_issues.append(f"EFL L0 failed to run: {type(exc).__name__}")
        try:
            from .holo.store import DB_NAME as HOLO_DB

            holo_db = self.home / HOLO_DB
            if holo_db.is_file():
                from .holo.store import HoloStore

                with HoloStore(self.home) as hs:
                    hv = hs.verify()
                broken = sorted(name for name, chk in hv.items() if not chk.get("ok"))
                ok_holo = not broken
                verify_metrics["holo_chain_ok"] = ok_holo
                verify_metrics["holo_entities"] = len(hv)
                if broken:
                    verify_metrics["holo_broken"] = broken[:20]
                    verify_issues.append(
                        f"Holo hash chain mismatch ({len(broken)} entity(s))"
                    )
        except Exception as exc:
            verify_metrics["holo_chain_ok"] = {"error": str(exc)}
            verify_issues.append(
                f"Holo chain check failed to run: {type(exc).__name__}"
            )
        efl_m = verify_metrics.get("efl") or {}
        v_summary = f"EFL L0 {efl_m.get('passed', '?')}/{efl_m.get('total', '?')}"
        if "holo_chain_ok" in verify_metrics:
            v_summary += f" · Holo chain={'ok' if verify_metrics['holo_chain_ok'] is True else 'check'}"
        report.gates.append(
            GateResult(
                tier="verify",
                verdict="FLAGGED"
                if verify_issues
                else ("PREVIEW" if dry_run else "KEPT"),
                summary=v_summary
                + (f" (issues: {', '.join(verify_issues)})" if verify_issues else ""),
                metrics=verify_metrics,
            )
        )

        if staged_trajs_now > 0:
            report.recommended_next.append(
                f"Review {staged_trajs_now} staged trajectory proposal(s) (`kgirl soup promote ID` after reading diffs)."
            )
        if flagged_edits:
            report.recommended_next.append(
                "Inspect flagged workspace diffs with `kgirl agent diff` and revert bad local edits with `kgirl agent undo`."
            )
        if active_trajs_now >= MIN_SUPPORT:
            report.recommended_next.append(
                "Export verified trajectories for Stage-2 training (`kgirl soup export-sft runs/tauls/jev.jsonl --role jev`)."
            )
        return report

    # ------------------------------------------------------------------ 4. One-Glance Cockpit Status
    def status(self) -> dict[str, Any]:
        from .agent_service import daemon_status
        from .doctor import collect as doctor_collect

        traj = self.inspect_trajectories()
        daemon = daemon_status(self.home)
        checks = [asdict(c) for c in doctor_collect(self.home)]
        routes = self.a.router.describe()
        from ..hardware import inspect_edge_hardware

        try:
            from ..guild.mode import current_mode

            guild = {"mode": current_mode(self.home).value}
        except Exception as exc:  # guild is optional and must never break Nexus
            guild = {"mode": "off", "reason": str(exc)}
        try:
            from ..efl.trajectories import DEAD_ENDS, INVARIANTS, TRAJECTORIES

            clusters = sorted({t.cluster for t in TRAJECTORIES})
            efl_info: dict[str, Any] = {
                "available": True,
                "trajectories": len(TRAJECTORIES),
                "clusters": clusters,
                "invariants": len(INVARIANTS),
                "dead_ends": len(DEAD_ENDS),
            }
        except Exception as exc:
            efl_info = {"available": False, "reason": str(exc)}
        try:
            from .llm.weights import discover_tauls_weights

            tauls_entries = discover_tauls_weights()
            active_sits = dict(getattr(self.a.router, "active_situations", {}) or {})
            reg = getattr(self.a.router, "registry", None)
            sit_names = sorted(reg.situations().keys()) if reg is not None else []
            weights_info: dict[str, Any] = {
                "tauls_checkpoints": len(tauls_entries),
                "active_situations": active_sits,
                "situations": sit_names,
            }
        except Exception as exc:
            weights_info = {
                "tauls_checkpoints": 0,
                "active_situations": {},
                "reason": str(exc),
            }
        stores_info: dict[str, Any] = {}
        for label, rel, sql in (
            # helix, holo and vessel are all vessel.matrixdb.MatrixDB files: one `entities` row per
            # helix session / holo entity / vessel; the console ledger keeps one `jobs` row per job.
            ("helix", "helix.db", "SELECT COUNT(*) FROM entities"),
            ("holo", "holo.db", "SELECT COUNT(*) FROM entities"),
            ("vessel", "vessel/matrix.db", "SELECT COUNT(*) FROM entities"),
            ("jobs", "console_jobs.db", "SELECT COUNT(*) FROM jobs"),
        ):
            fp = self.home / rel
            if not fp.is_file():
                stores_info[label] = {"present": False, "rows": 0}
                continue
            try:
                con = sqlite3.connect(f"file:{fp}?mode=ro", uri=True, timeout=2.0)
                try:
                    n = int(con.execute(sql).fetchone()[0])
                finally:
                    con.close()
                stores_info[label] = {"present": True, "rows": n}
            except Exception:
                stores_info[label] = {"present": True, "rows": None}
        return {
            "home": str(self.home),
            "daemon": daemon,
            "routes": routes,
            "trajectories": traj.to_dict(),
            "health_checks": checks,
            "edge_hardware": inspect_edge_hardware(self.home),
            "guild": guild,
            "efl_trajectories": efl_info,
            "weights": weights_info,
            "stores": stores_info,
        }

    def render_status(self, status: dict[str, Any] | None = None) -> str:
        st = status if status is not None else self.status()
        dm = st["daemon"]
        d_line = (
            f"running pid={dm.get('pid')} socket={dm.get('socket')} requests={dm.get('requests_total', 0)}"
            if dm.get("running")
            else f"standalone / stopped (start with `kgirl daemon start`; socket={dm.get('socket')})"
        )
        checks = st["health_checks"]
        ok_n = sum(1 for c in checks if c["status"] == "OK")
        warn_n = sum(1 for c in checks if c["status"] == "WARN")
        fail_n = sum(1 for c in checks if c["status"] == "FAIL")

        edge = st.get("edge_hardware", {})
        vault = edge.get("vault", {})
        pocket = edge.get("pocket", {})
        efl = st.get("efl_trajectories") or {}
        wt = st.get("weights") or {}
        lines = [
            "╔══ kgirl Nexus — Unified Convenience & Self-Learning Environment ══╗",
            f"  daemon     : {d_line}",
            f"  doctor     : {ok_n} OK · {warn_n} WARN · {fail_n} FAIL",
            f"  guild      : {st.get('guild', {}).get('mode', 'off')} · "
            f"pocket={'up' if pocket.get('up') else 'down'} · "
            f"vault={'mounted' if vault.get('mounted') else 'unmounted'}",
        ]
        if efl.get("available"):
            lines.append(
                f"  efl        : {efl.get('trajectories', 0)} research trajectories · "
                f"{efl.get('invariants', 0)} invariants · {efl.get('dead_ends', 0)} dead ends (`kgirl efl verify`)"
            )
        if wt:
            sits = wt.get("active_situations") or {}
            sit_txt = (
                ", ".join(f"{r}={s}" for r, s in sorted(sits.items())) or "default"
            )
            lines.append(
                f"  weights    : {wt.get('tauls_checkpoints', 0)} local TA-ULS checkpoint entry(s) · "
                f"situations={sit_txt} (`kgirl chat` /model)"
            )
        stores = st.get("stores") or {}
        if stores:
            parts = []
            for k in ("helix", "holo", "vessel", "jobs"):
                info = stores.get(k) or {}
                if info.get("present"):
                    rows = info.get("rows")
                    parts.append(f"{k}={rows if rows is not None else 'on'}")
                else:
                    parts.append(f"{k}=off")
            lines.append(f"  stores     : {' · '.join(parts)}")
        for role in ("chat", "smith", "jev", "build"):
            if role in st["routes"]:
                lines.append(f"  route[{role:<5}]: {' | '.join(st['routes'][role])}")
        lines.append("")
        lines.append(self.inspect_trajectories().render())
        lines.extend(
            [
                "",
                "  quick commands:",
                '    kgirl nexus reason "<goal>" -w .      # System-1 intuition + live symbols + blast radius',
                "    kgirl nexus learn --dry-run           # preview Enhance -> Improve -> Upgrade gates",
                "    kgirl nexus checkpoint                # atomic SQLite-safe backup of local trajectories",
                "    kgirl ui  |  kgirl console            # terminal TUI or localhost web surface",
            ]
        )
        return "\n".join(lines)


import shlex  # placed after class definitions for clean module top-to-bottom reading
