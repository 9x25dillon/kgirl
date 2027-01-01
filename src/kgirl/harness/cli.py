"""Command line: `python -m kgirl.harness <command>` (PYTHONPATH=src from the repo root)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .assistant import Assistant
from .atlas import architecture_card, blast_radius, coupling, render_card
from .jev import SwarmConfig
from .report import atlas_report


def _assistant(args) -> Assistant:
    return Assistant(home=args.home, swarm_config=SwarmConfig(keep_workspaces=getattr(args, "keep", False)))


def _helix_argv(argv: list[str]) -> list[str] | None:
    """The args after a leading `helix` verb, or None when the command is not helix. The harness --home
    prefix is bridged into the helix CLI unless helix was given its own. Everything else is forwarded
    verbatim: argparse.REMAINDER drops leading options, and the helix CLI owns its own flags."""
    i, home = 0, None
    while i < len(argv):
        if argv[i] == "--home" and i + 1 < len(argv):
            home, i = argv[i + 1], i + 2
        elif argv[i].startswith("--home="):
            home, i = argv[i].split("=", 1)[1], i + 1
        else:
            break
    if i >= len(argv) or argv[i] != "helix":
        return None
    rest = argv[i + 1:]
    if home is not None and not any(a == "--home" or a.startswith("--home=") for a in rest):
        rest = ["--home", home] + rest
    return rest


def _holo_argv(argv: list[str]) -> list[str] | None:
    """The args after a leading `holo` verb, or None when the command is not holo. Same --home bridge as
    `_helix_argv`; the holo verb owns its subparsers here (the holo module CLI has no verify/overlaps)."""
    i, home = 0, None
    while i < len(argv):
        if argv[i] == "--home" and i + 1 < len(argv):
            home, i = argv[i + 1], i + 2
        elif argv[i].startswith("--home="):
            home, i = argv[i].split("=", 1)[1], i + 1
        else:
            break
    if i >= len(argv) or argv[i] != "holo":
        return None
    rest = argv[i + 1:]
    if home is not None and not any(a == "--home" or a.startswith("--home=") for a in rest):
        rest = ["--home", home] + rest
    return rest


def _holo_main(argv: list[str]) -> int:
    """`kgirl holo build | status | query | verify | overlaps | owners` — the console Holo view from a shell,
    as JSON. Public holo API only; errors print `holo: <message>` and return 1, like the holo module CLI."""
    from .holo import HoloError, HoloStore, build, status
    from .holo.store import PER_CELL, SEED
    ap = argparse.ArgumentParser(prog="kgirl holo", description="overlapping matrix stores with provenance")
    ap.add_argument("--home", help="state dir (default $KGIRL_HOME or ~/.kgirl)")
    sub = ap.add_subparsers(dest="holo_cmd", required=True)
    p = sub.add_parser("build", help="derive the store from the chunk index (offline; no model call)")
    p.add_argument("--chunks-db", help="chunk index (default $KGIRL_CHUNKS_DB, else HOME/chunks/all/all-repos.db)")
    p.add_argument("--matrix", help="KGVM matrix (default $KGIRL_MATRIX, else HOME/chunks/all/all-repos.kgvm)")
    p.add_argument("--per-cell", type=int, default=PER_CELL,
                   help=f"chunk vectors kept per (repository, kind) cell (default {PER_CELL}; 0 keeps all)")
    p.add_argument("--seed", type=float, default=SEED, help=f"chaos seed of the sample (default {SEED})")
    p.add_argument("--no-soup", action="store_true", help="leave the Soup evidence tables out")
    sub.add_parser("status", help="entities, storage, chain verification, the last build")
    p = sub.add_parser("query", help="search the space; hits carry owning entities and digests")
    p.add_argument("--text", help="a question (embedded with the matrix's model: one model call)")
    p.add_argument("--vector", help="a .npy file holding the query vector (no model call)")
    p.add_argument("-k", type=int, default=8)
    sub.add_parser("verify", help="recompute every entity's hash chain; list matrices without a ledger entry")
    sub.add_parser("overlaps", help="chunk digests recorded under two or more entities, with their owners")
    p = sub.add_parser("owners", help="every entity that recorded a matrix digest")
    p.add_argument("--digest", required=True)
    args = ap.parse_args(argv)
    try:
        if args.holo_cmd == "build":
            out = build(args.home, chunks_db=args.chunks_db, matrix=args.matrix, per_cell=args.per_cell or None,
                        seed=args.seed, use_soup=not args.no_soup)
        elif args.holo_cmd == "status":
            out = status(args.home)
        else:
            if status(args.home)["built"] is None:           # do not create an empty store just to say so
                raise HoloError("the holo store has not been built yet: run `kgirl holo build` first")
            if args.holo_cmd == "query":
                if bool(args.text) == bool(args.vector):
                    ap.error("query needs exactly one of --text and --vector")
                import numpy as np

                from .holo import query
                q = args.text if args.text else np.load(args.vector, allow_pickle=False)
                with HoloStore(args.home) as store:
                    out = query(store, q, args.k)
            elif args.holo_cmd == "verify":
                with HoloStore(args.home) as store:
                    out = store.verify()
            elif args.holo_cmd == "overlaps":
                with HoloStore(args.home) as store:
                    out = store.overlaps()
            else:
                with HoloStore(args.home) as store:
                    out = {"digest": args.digest, "owners": store.owners(args.digest)}
    except (HoloError, FileNotFoundError, ValueError) as exc:
        print(f"holo: {exc}", file=sys.stderr)
        return 1
    json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
    print()
    return 0


def _tool_argv(argv: list[str], verb: str) -> tuple[str | None, list[str]] | None:
    """Return `(home, rest)` when `argv` invokes `verb` after optional `--home`, else None."""
    i, home = 0, None
    while i < len(argv):
        if argv[i] == "--home" and i + 1 < len(argv):
            home, i = argv[i + 1], i + 2
        elif argv[i].startswith("--home="):
            home, i = argv[i].split("=", 1)[1], i + 1
        else:
            break
    if i >= len(argv) or argv[i] != verb:
        return None
    return home, argv[i + 1:]


def _bundled_tools_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "tools"


def _run_bundled_tool(verb: str, home: str | None, rest: list[str]) -> int:
    """Run a bundled standalone tool under `<repo>/tools/` with arguments forwarded verbatim."""
    targets = {
        "pocket": _bundled_tools_dir() / "pocket" / "kgirl-pocket",
        "rescue": _bundled_tools_dir() / "rescue" / "scripts" / "rescue.py",
    }
    entry = targets[verb]
    if not entry.is_file():
        print(f"{verb}: bundled tool not found at {entry}", file=sys.stderr)
        return 1
    env = os.environ.copy()
    if home is not None:
        env["KGIRL_HOME"] = home
    return subprocess.run([sys.executable, str(entry), *rest], env=env).returncode


def _print_bundled_tools(as_json: bool) -> int:
    tools_dir = _bundled_tools_dir()
    specs = (
        ("pocket", "pocket/kgirl-pocket", "kgirl pocket <cmd>",
         "Pixel/Termux USB mini-brain node and off-site vault backup"),
        ("rescue", "rescue/scripts/rescue.py", "kgirl rescue <cmd>",
         "Cross-product stale-work scanner, recorder, and Git plumbing snapshotter"),
        ("web", "web/deploy.sh", "sh tools/web/deploy.sh",
         "OpenWrt R7800 search UI and desktop kgirl-lanchat CGI proxy deployer"),
        ("helix_kernel", "helix_kernel/helix_kernel.py", "python3 tools/helix_kernel/run_tests.py",
         "Standalone zero-dependency HELIX-9 durable state kernel and failure taxonomy"),
    )
    rows = [{
        "name": name,
        "path": str(tools_dir / rel),
        "exists": (tools_dir / rel).is_file(),
        "usage": usage,
        "summary": summary,
    } for name, rel, usage, summary in specs]
    if as_json:
        json.dump(rows, sys.stdout, indent=2)
        print()
        return 0
    for row in rows:
        mark = "ok" if row["exists"] else "missing"
        print(f"{row['name']:<14} [{mark:<7}] {row['usage']:<38} {row['summary']}")
        print(f"  {row['path']}")
    return 0


def _efl_argv(argv: list[str]) -> list[str] | None:
    """The args after a leading `efl` verb, or None when the command is not efl."""
    i = 0
    while i < len(argv):
        if argv[i] == "--home" and i + 1 < len(argv):
            i += 2
        elif argv[i].startswith("--home="):
            i += 1
        else:
            break
    if i >= len(argv) or argv[i] != "efl":
        return None
    return argv[i + 1:]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    efl = _efl_argv(argv)
    if efl is not None:
        from ..efl.__main__ import main as efl_main
        return efl_main(efl)
    helix = _helix_argv(argv)
    if helix is not None:
        from .helix.__main__ import main as helix_main
        return helix_main(helix)
    holo = _holo_argv(argv)
    if holo is not None:
        return _holo_main(holo)
    for tool_verb in ("pocket", "rescue"):
        matched = _tool_argv(argv, tool_verb)
        if matched is not None:
            return _run_bundled_tool(tool_verb, matched[0], matched[1])
    ap = argparse.ArgumentParser(prog="kgirl.harness", description="repo-aware personal coding assistant")
    ap.add_argument("--home", help="state dir (default $KGIRL_HOME or ~/.kgirl)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="index local paths, owner/repo or git URLs into the atlas")
    p.add_argument("sources", nargs="+")
    p.add_argument("--refresh", action="store_true", help="re-fetch cached clones")
    p = sub.add_parser("chunks", help="rebuild the hybrid-search index (chunk text + vectors) from every indexed "
                                      "git repo's committed files")
    p.add_argument("--out", help="directory for all-repos.db and all-repos.kgvm (default $KGIRL_HOME/chunks/all)")
    p.add_argument("--exclude", action="append", default=[], metavar="REPO", help="leave an indexed repo out")
    p.add_argument("--gpu", action="store_true", help="embed on the GPU (faster, but takes GPU memory)")
    sub.add_parser("repos", help="list indexed repos")
    p = sub.add_parser("qincrs", help="register distinct QINCRS files as Atlas instances (never touches numbskull)")
    p.add_argument("files", nargs="+")
    p = sub.add_parser("search", help="symbol search across repos")
    p.add_argument("query")
    p.add_argument("--repo")
    p.add_argument("-n", type=int, default=15)
    p = sub.add_parser("card", help="architecture card of a repo")
    p.add_argument("repo")
    p.add_argument("--summarize", action="store_true", help="ask the scout model for a prose summary")
    p = sub.add_parser("blast", help="blast radius of a file or symbol")
    p.add_argument("target")
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("coupling", help="rank repos by coupling into a hub repo")
    p.add_argument("--hub", default="kgirl")
    p = sub.add_parser("report", help="write the markdown atlas report")
    p.add_argument("--hub", default="kgirl")
    p.add_argument("-o", "--out", default="-")
    p = sub.add_parser("ask", help="ask about your repos")
    p.add_argument("question")
    p.add_argument("--repo")
    p = sub.add_parser("task", help="run a Jev swarm on a coding goal")
    p.add_argument("goal")
    p.add_argument("--repo", required=True, help="path of the repo to work on")
    p.add_argument("--verify", help="verification command, e.g. 'python -m pytest -q tests/test_x.py'")
    p.add_argument("-n", "--size", type=int, default=None,
                   help="agents (default: the metabolism's replication criterion; 3 with KGIRL_LIFE=0)")
    p.add_argument("--apply", action="store_true", help="write the accepted diff into the repo")
    p.add_argument("--keep", action="store_true", help="keep agent workspaces for inspection")
    p = sub.add_parser("soup", help="memory pool")
    ss = p.add_subparsers(dest="soup_cmd", required=True)
    q = ss.add_parser("add")
    q.add_argument("text")
    q.add_argument("--kind", default="note")
    q.add_argument("--tags", default="")
    q.add_argument("--scope", default="*")
    q = ss.add_parser("recall")
    q.add_argument("query")
    q.add_argument("--budget", type=int, default=600)
    q.add_argument("--scope")
    ss.add_parser("stats")
    ss.add_parser("curate")
    q = ss.add_parser("embed", help="add the missing memory vectors (CPU embedding with nomic-embed-text)")
    q.add_argument("--batch", type=int, default=64)
    q = ss.add_parser("promote", help="make a staged fragment (for example one written over MCP) recallable")
    q.add_argument("id", type=int)
    q = ss.add_parser("ledger")
    q.add_argument("-n", type=int, default=30)
    q = ss.add_parser("export-sft", help="accepted trajectories as JSONL for local fine-tuning")
    q.add_argument("out")
    q.add_argument("--role", choices=("diff", "jev", "smith"), default="diff",
                   help="diff: goal -> winner diff (default; kgirl.tauls reads it); jev: prompt -> one-line "
                        "decision; smith: EDIT prompt -> applied SEARCH/REPLACE")
    p = sub.add_parser("skills", help="forge skills from verified routines; export as Claude Code skills")
    sk = p.add_subparsers(dest="skills_cmd", required=True)
    q = sk.add_parser("forge")
    q.add_argument("--min-support", type=int, default=2)
    q.add_argument("--min-utility", type=float, default=0.5)
    q.add_argument("--export", help="directory for <name>/SKILL.md (e.g. .claude/skills)")
    sk.add_parser("list")
    p = sub.add_parser("vitals", help="the harness metabolism: reserve, organization, coherence, swarm plan")
    p.add_argument("--json", action="store_true")
    sub.add_parser("route", help="show which backend serves each role")
    p = sub.add_parser("trace", help="tail the Hermes trace")
    p.add_argument("-n", type=int, default=40)
    p = sub.add_parser("mcp", help="serve the harness over MCP (stdio; proxies to shared daemon when KGIRL_MCP_DAEMON=1)")
    p.add_argument("--daemon", action="store_true", help="connect to (or auto-start) the shared local daemon")
    p.add_argument("--standalone", action="store_true", help="run in-process without connecting to the shared daemon")
    p = sub.add_parser("daemon", help="shared local kgirl coding service daemon (one GPU queue & undo journal for all CLIs)")
    ds = p.add_subparsers(dest="daemon_cmd", required=True)
    ds.add_parser("start", help="start the local Unix-socket daemon in the background")
    ds.add_parser("stop", help="stop the running local daemon")
    ds.add_parser("restart", help="restart the local daemon cleanly")
    q = ds.add_parser("status", help="show live daemon status, GPU gate, connected clients and active jobs")
    q.add_argument("--json", action="store_true")
    ds.add_parser("serve", help="run the daemon in the foreground (used by start / auto-start)")
    p = sub.add_parser("agent", help="drive the autonomous coding agent and workspace journal from the shell")
    ag = p.add_subparsers(dest="agent_cmd", required=True)
    q = ag.add_parser("code", help="run kgirl's local autonomous coding agent on a workspace goal")
    q.add_argument("goal")
    q.add_argument("-w", "--workspace", default=".", help="project directory (default: current directory)")
    q.add_argument("--files", action="append", default=[], help="target file(s) to preload (repeatable)")
    q.add_argument("--verify", help="verification command to run and self-repair against")
    q.add_argument("--stage", action="store_true", help="run in a sandbox copy and stage a patch_id instead of applying")
    q.add_argument("--max-steps", type=int, default=12)
    q = ag.add_parser("edit", help="spec-first multi-candidate Builder edit on an existing file")
    q.add_argument("spec", help="spec text or @file")
    q.add_argument("-w", "--workspace", default=".")
    q.add_argument("--path", required=True, help="relative path inside workspace to edit")
    q.add_argument("--tests", action="append", default=[])
    q.add_argument("--stage", action="store_true")
    q = ag.add_parser("diff", help="show active journaled diff for a workspace")
    q.add_argument("-w", "--workspace", default=".")
    q = ag.add_parser("undo", help="revert kgirl's last N journaled edits in a workspace")
    q.add_argument("-w", "--workspace", default=".")
    q.add_argument("-n", "--steps", type=int, default=1)
    q = ag.add_parser("apply", help="apply a staged patch_id")
    q.add_argument("patch_id")
    ag.add_parser("status", help="show coding service status, journal and pending patches")
    p = sub.add_parser("nexus", help="unified convenience cockpit: trajectory continuity, System-1/2 intuitive "
                                     "reasoning, and monotone Enhance -> Improve -> Upgrade self-learning")
    p.add_argument("--json", action="store_true", help="machine-readable JSON output")
    p.add_argument("--tauls-dir", help="TA-ULS lifecycle directory (default runs/tauls/lifecycle)")
    nx = p.add_subparsers(dest="nexus_cmd", required=False)
    q = nx.add_parser("status", help="one-glance cockpit: daemon, doctor, routes, metabolism and trajectories")
    q.add_argument("--json", action="store_true")
    q = nx.add_parser("reason", help="dual-process System-1/2 intuitive briefing + live overlay + blast radius")
    q.add_argument("goal")
    q.add_argument("-w", "--workspace", help="project workspace directory for live symbol overlay")
    q.add_argument("--repo", help="indexed Atlas repository scope")
    q.add_argument("--threshold", type=float, default=0.60, help="System-1 confidence threshold (default 0.60)")
    q.add_argument("--json", action="store_true")
    q = nx.add_parser("learn", help="run the monotone Improve -> Enhance -> Upgrade self-learning gates")
    q.add_argument("--dry-run", action="store_true", help="preview every gate with zero mutations")
    q.add_argument("--online", action="store_true", help="also invoke the chat LLM for conversation reflection/profile")
    q.add_argument("--dataset", help="optional JSONL path to export approved chat SFT exchanges")
    q.add_argument("--evolve-llm", action="store_true", help="also run TA-ULS session-evolve capacity/weight gate")
    q.add_argument("--preset", default="tiny", help="TA-ULS preset when --evolve-llm is set (default tiny)")
    q.add_argument("--json", action="store_true")
    q = nx.add_parser("trajectories", help="audit local machine trajectories across Soup, chats, journal and life")
    q.add_argument("--json", action="store_true")
    q = nx.add_parser("checkpoint", help="create an online-SQLite-safe backup snapshot of local trajectory stores")
    q.add_argument("-o", "--out", help="destination snapshot folder (default $KGIRL_HOME/checkpoints/trajectories-*)")
    q.add_argument("--json", action="store_true")
    sub.add_parser("efl", help="Emergent Fractal Law v2.0: L0 checks, 4-cell closure, wake PDE, AI coherence, and "
                               "research trajectory registry (verify | closure | coherence | wake | dimension | "
                               "trajectories; `efl -h` for options)")
    sub.add_parser("helix", help="HELIX-9 orchestration: run within a token budget, versioned STATE, transcript "
                                 "audit (run | state | history | diff | verify | ingest | floor | audit; "
                                 "options after the verb go to the helix CLI, `helix -h`)")
    sub.add_parser("holo", help="overlapping matrix stores with provenance (build | status | query | verify | "
                                "overlaps | owners; `holo -h` for options)")
    sub.add_parser("pocket", help="Pixel/Termux USB mini-brain node and off-site vault backup "
                                  "(status | backup | drill | up | down | bench | guard | watch | surface)")
    sub.add_parser("rescue", help="cross-product stale-work recovery (scan | record | commit; `rescue -h` for options)")
    p = sub.add_parser("tools", help="list bundled standalone tools under tools/")
    p.add_argument("--json", action="store_true")
    from .cli_mind import add_parsers as add_mind_parsers
    add_mind_parsers(sub)

    args = ap.parse_args(argv)
    if args.cmd == "tools":
        return _print_bundled_tools(args.json)
    if args.cmd == "doctor":
        from .doctor import run as run_doctor
        return run_doctor(args.home, args.json)
    if args.cmd == "daemon":
        return _daemon(args)
    if args.cmd == "mcp":
        return _mcp(args)
    a = _assistant(args)
    try:
        return _run(a, args)
    finally:
        a.close()


def _run(a: Assistant, args) -> int:
    cmd = args.cmd
    from .cli_mind import run as run_mind
    rc = run_mind(a, args)
    if rc is not None:
        return rc
    if cmd == "index":
        for st in a.index(args.sources, refresh=args.refresh):
            print(f"{st.repo:<40} files={st.scanned:<5} changed={st.changed:<5} removed={st.removed:<4} "
                  f"symbols+={st.symbols}")
        for spec, err in a.index_failures:
            print(f"FAILED {spec}: {err}", file=sys.stderr)
        if a.index_failures:
            return 1
    elif cmd == "chunks":
        return _chunks(a, args)
    elif cmd == "qincrs":
        from .atlas.instances import register_qincrs
        for inst in register_qincrs(a.atlas, args.files):
            print(f"{inst.repo:<18} {inst.filename}  ({len(inst.paths)} cop{'y' if len(inst.paths) == 1 else 'ies'})")
    elif cmd == "repos":
        for r in a.atlas.repos():
            print(f"{r['name']:<40} files={r['nfiles']:<5} symbols={r['nsymbols']:<6} {r['root']}")
    elif cmd == "search":
        for h in a.atlas.search(args.query, args.n, args.repo):
            print(f"{h.cite():<70} {h.kind:<8} {h.signature[:90]}")
    elif cmd == "card":
        if args.summarize:
            print(a.summarize_repo(args.repo), end="\n\n")
        print(render_card(architecture_card(a.atlas, args.repo)))
    elif cmd == "blast":
        rep = blast_radius(a.atlas, args.target, args.depth)
        print(json.dumps(rep.to_dict(), indent=2) if args.json else rep.render(80))
    elif cmd == "coupling":
        for c in coupling(a.atlas, args.hub):
            print(f"{c.repo:<40} score={c.score:>7.1f} imp->={c.imports_from:<3} imp<-={c.imports_into:<3} "
                  f"clones={c.clones:<5} names={c.shared_names:<4} exposed={c.hub_files_exposed}")
    elif cmd == "report":
        text = atlas_report(a.atlas, args.hub)
        if args.out == "-":
            print(text)
        else:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
            print(f"wrote {args.out}")
    elif cmd == "ask":
        ans = a.ask(args.question, args.repo)
        print(ans.text)
        if ans.citations:
            print(f"\n[{ans.intent} via {ans.backend}; ~{ans.context_tokens} ctx tokens] "
                  + ", ".join(ans.citations[:10]))
    elif cmd == "task":
        from .mind.mind import episode
        verify = shlex.split(args.verify) if args.verify else None
        with episode(getattr(a, "bus", None), "task", 0, "smith"):
            res = a.task(args.goal, args.repo, verify, size=args.size, apply=args.apply)
        print(res.render())
        if args.apply and res.applied:
            # the run's trajectory is staged until a person accepts its diff: applying it is that acceptance
            ids = _promote_trajectories(res, a.soup)
            if ids:
                print("promoted to memory: " + ", ".join(f"#{i}" for i in ids))
        return 0 if res.winner else 1
    elif cmd == "soup":
        return _soup(a, args)
    elif cmd == "skills":
        from .skills import export, forge
        if args.skills_cmd == "forge":
            skills = forge(a.soup, args.min_support, args.min_utility)
            for s in skills:
                print(f"{s.name:<40} support={s.support:<3} utility={s.utility:.2f} {s.scope:<16} {s.shape()}")
            if not skills:
                print("no routine has enough verified support yet")
            if args.export:
                for f in export(skills, args.export):
                    print(f"wrote {f}")
        else:
            for f in a.soup.all(kind="skill"):
                print(f"#{f.id:<5} {f.status:<8} u={f.utility:.2f} {f.text}")
    elif cmd == "vitals":
        from .metabolism import render
        if a.metabolism is None:
            print("the metabolism is off (KGIRL_LIFE=0)")
            return 0
        v = a.metabolism.vitals()
        print(json.dumps(v, indent=2, default=float) if args.json else render(v))
    elif cmd == "route":
        for role, chain in a.router.describe().items():
            print(f"{role:<6} -> " + "  |  ".join(chain))
    elif cmd == "trace":
        path = a.home / "trace.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()[-args.n:] if path.exists() else []
        for ln in lines:
            e = json.loads(ln)
            print(f"{e['topic']:<22} {e['sender']:<10} corr={e['correlation_id'] or e['id']} "
                  f"{json.dumps(e['payload'], ensure_ascii=False)[:120]}")
    elif cmd == "agent":
        return _agent(a, args)
    elif cmd == "nexus":
        return _nexus(a, args)
    return 0


def _home_path(args) -> Path:
    from .util import harness_home
    return Path(args.home).expanduser() if getattr(args, "home", None) else harness_home()


def _mcp(args) -> int:
    from .agent_service import daemon_enabled, ensure_daemon, serve_stdio_proxy
    from .mcp_server import MCPServer

    home = _home_path(args)
    use_daemon = not getattr(args, "standalone", False) and (getattr(args, "daemon", False) or daemon_enabled())
    if use_daemon:
        sock = ensure_daemon(home)
        if sock is not None:
            fallback_holder: list[Assistant] = []

            def _make_fallback() -> MCPServer:
                fa = _assistant(args)
                fallback_holder.append(fa)
                return MCPServer(fa)

            try:
                serve_stdio_proxy(sock, fallback_factory=_make_fallback)
            finally:
                for fa in fallback_holder:
                    fa.close()
            return 0
    a = _assistant(args)
    srv = MCPServer(a)
    try:
        srv.serve()
    finally:
        srv.close()
        a.close()
    return 0


def _daemon(args) -> int:
    import signal

    from .agent_service import DaemonServer, daemon_status, ensure_daemon, stop_daemon

    home = _home_path(args)
    c = args.daemon_cmd
    if c == "status":
        st = daemon_status(home)
        if getattr(args, "json", False):
            print(json.dumps(st, indent=2, ensure_ascii=False, default=str))
        elif not st.get("running"):
            print(f"stopped (socket: {st.get('socket')})")
        else:
            gpu = st.get("gpu_gate") or {}
            stale = " [STALE CODE — run `kgirl daemon restart`]" if st.get("stale_code") else ""
            print(f"running pid={st.get('pid')} uptime={st.get('uptime_s')}s clients={st.get('connected_clients', 0)} "
                  f"requests={st.get('requests_total', 0)} gpu={gpu.get('busy', 0)}/{gpu.get('slots', 1)} "
                  f"socket={st.get('socket')}{stale}")
            edge = st.get("edge_resources") or {}
            for name, resource in (edge.get("resources") or {}).items():
                detail = resource.get("pid") or resource.get("reason") or "unknown"
                print(f"  edge {name}: {resource.get('state', 'unknown')} ({detail})")
            if st.get("active_jobs"):
                for j in st["active_jobs"]:
                    print(f"  job {j['id']} [{j['state']}] {j['kind']} caller={j['caller']} {j['summary']}")
        return 0 if st.get("running") or c != "status" else 1
    if c == "start":
        sock = ensure_daemon(home)
        if sock is None:
            print("failed to start kgirl daemon (check ~/.kgirl/agent.log)", file=sys.stderr)
            return 1
        st = daemon_status(home, sock)
        print(f"kgirl daemon running pid={st.get('pid')} socket={sock}")
        return 0
    if c == "stop":
        stopped = stop_daemon(home)
        print("kgirl daemon stopped" if stopped else "kgirl daemon was not running")
        return 0
    if c == "restart":
        stop_daemon(home)
        sock = ensure_daemon(home)
        if sock is None:
            print("failed to restart kgirl daemon (check ~/.kgirl/agent.log)", file=sys.stderr)
            return 1
        st = daemon_status(home, sock)
        print(f"kgirl daemon restarted pid={st.get('pid')} socket={sock}")
        return 0
    # serve (foreground)
    a = _assistant(args)
    try:
        srv = DaemonServer(a)
        from .edge_startup import start_edge_resources
        srv.edge_resources = start_edge_resources(home)
    except RuntimeError as exc:
        print(f"kgirl daemon: {exc}", file=sys.stderr)
        a.close()
        return 1

    def _on_signal(signum, frame):
        import threading
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        a.close()
    return 0


def _agent(a: Assistant, args) -> int:
    from .agent_service import CodingService

    svc = CodingService(a, allow_agent=True, mode="cli")
    try:
        c = args.agent_cmd
        if c == "code":
            print(svc.code(
                args.goal,
                args.workspace,
                files=args.files or None,
                verify=args.verify,
                apply=not args.stage,
                max_steps=args.max_steps,
                caller="cli",
            ))
        elif c == "edit":
            spec = Path(args.spec[1:]).read_text(encoding="utf-8") if args.spec.startswith("@") else args.spec
            print(svc.edit_file_spec(
                spec,
                args.workspace,
                args.path,
                tests=args.tests or None,
                apply=not args.stage,
                caller="cli",
            ))
        elif c == "diff":
            print(svc.diff(args.workspace))
        elif c == "undo":
            print(svc.undo(args.workspace, steps=args.steps, caller="cli"))
        elif c == "apply":
            print(svc.apply(args.patch_id, caller="cli"))
        elif c == "status":
            print(json.dumps(svc.status(), indent=2, ensure_ascii=False, default=str))
        return 0
    finally:
        svc.close()


def _nexus(a: Assistant, args) -> int:
    from .nexus import Nexus

    nx = Nexus(a, tauls_dir=getattr(args, "tauls_dir", None))
    sub = getattr(args, "nexus_cmd", None) or "status"
    as_json = bool(getattr(args, "json", False))
    if sub == "status":
        print(json.dumps(nx.status(), indent=2, ensure_ascii=False, default=str) if as_json else nx.render_status())
    elif sub == "trajectories":
        tr = nx.inspect_trajectories()
        print(json.dumps(tr.to_dict(), indent=2, ensure_ascii=False, default=str) if as_json else tr.render())
    elif sub == "checkpoint":
        mf = nx.checkpoint_trajectories(getattr(args, "out", None))
        if as_json:
            print(json.dumps(mf, indent=2, ensure_ascii=False, default=str))
        else:
            print(f"checkpoint saved: {mf['checkpoint_dir']} ({len(mf['files'])} store(s) verified by sha256)")
            for rel, meta in mf["files"].items():
                print(f"  • {rel:<28} {meta['bytes']:>9} B  sha256:{meta['sha256'][:16]}…")
    elif sub == "reason":
        plan = nx.reason(args.goal, workspace=args.workspace, repo=args.repo, threshold=args.threshold)
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False, default=str) if as_json else plan.render())
    elif sub == "learn":
        rep = nx.learn(
            dry_run=args.dry_run,
            offline=not args.online,
            dataset=args.dataset,
            evolve_llm=args.evolve_llm,
            tauls_preset=args.preset,
        )
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False, default=str) if as_json else rep.render())
    return 0


def _chunks(a: Assistant, args) -> int:
    from .atlas.chunks import build_committed
    from .atlas.store import _git_head
    from .atlas.vectors import DEFAULT_MODEL, ollama_embedder
    from .atlas.vectors import build as build_vectors
    indexed = {r["name"]: Path(r["root"]) for r in a.atlas.repos()}
    unknown = sorted(set(args.exclude) - set(indexed))
    if unknown:
        print(f"--exclude names no indexed repo: {', '.join(unknown)} (see `repos`)", file=sys.stderr)
        return 2
    repos = [(name, root) for name, root in indexed.items() if name not in args.exclude and _git_head(root)]
    for name in sorted(set(indexed) - {n for n, _ in repos}):
        print(f"skipped {name}: {'excluded' if name in args.exclude else 'not a git checkout'}")
    if not repos:
        print("no indexed git repos; run `index` first", file=sys.stderr)
        return 1
    out = Path(args.out) if args.out else a.home / "chunks" / "all"
    out.mkdir(parents=True, exist_ok=True)
    db_new, matrix_new = out / "all-repos.db.new", out / "all-repos.kgvm.new"
    st = build_committed(repos, db_new)
    for f in st["filtered"]:
        print(f"filtered {f}")
    print(f"{len(repos)} repos, {st['files']} files, {st['chunks']} chunks, {len(st['filtered'])} files filtered")
    vec = build_vectors(db_new, matrix_new, ollama_embedder(DEFAULT_MODEL, cpu=not args.gpu), DEFAULT_MODEL,
                        progress=lambda d, n: print(f"\rembedding {d}/{n}", end="", file=sys.stderr, flush=True),
                        cache=a.home / "chunks" / "embed-cache.db")
    # Swap both only once both exist: a new chunk DB beside an old matrix would map vectors to the wrong chunks.
    db_new.replace(out / "all-repos.db")
    matrix_new.replace(out / "all-repos.kgvm")
    print(f"\nembedded {vec['embedded']} new chunks of {vec['count']}; wrote {out / 'all-repos.db'} "
          f"and {out / 'all-repos.kgvm'}")
    return 0


def _promote_trajectories(res, soup) -> list[int]:
    """The Jev lane's `promote_trajectories(res, soup)`: the trajectory ids it promoted."""
    from .jev.swarm import promote_trajectories
    return list(promote_trajectories(res, soup) or [])


def _soup(a: Assistant, args) -> int:
    c = args.soup_cmd
    if c == "add":
        print(f"#{a.soup.add(args.text, args.kind, args.tags, 'user', args.scope)}")
    elif c == "recall":
        rec = a.soup.recall(args.query, args.budget, scope=args.scope)
        print(rec.render() or "(nothing)")
        print(f"[{rec.tokens}/{rec.budget} tokens]")
    elif c == "stats":
        print(json.dumps(a.soup.stats(), indent=2))
    elif c == "embed":
        backfill = getattr(a.soup, "backfill_vectors", None)
        if backfill is None:
            print("this build's memory has no vectors yet (the memory lane adds Soup.backfill_vectors)")
            return 1
        from .atlas.vectors import ollama_embedder
        print(f"embedded {backfill(ollama_embedder(cpu=True), batch=args.batch)} fragment(s)")
    elif c == "promote":
        a.soup.set_status(args.id, "active", "promoted by user")
        print(f"#{args.id} active")
    elif c == "curate":
        rep = a.curator.step()
        print(f"promoted={rep.promoted} retired={rep.retired} expired={rep.expired}")
    elif c == "ledger":
        for r in a.soup.ledger(limit=args.n):
            print(f"{r['seq']:>6} {r['op']:<10} #{r['fragment_id'] or '-':<5} {r['before'] or ''}->{r['after'] or ''} "
                  f"{r['detail'] or ''}")
    elif c == "export-sft":
        from .sft import export
        n = export(a.soup, args.out, args.role)                    # active trajectories only
        print(f"wrote {n} {args.role} examples to {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
