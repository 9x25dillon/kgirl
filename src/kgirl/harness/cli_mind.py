"""CLI verbs for kgirl's mind: chat, build, write, evolve, convo, console, ui. Wired into cli.py."""

from __future__ import annotations

import re
import shlex
import sys
from pathlib import Path

VERBS = ("chat", "build", "write", "evolve", "convo", "console", "ui")

CHAT_HELP = """conversation
  /new [title]      start a new conversation        /recap          what this conversation is about
  /list             recent conversations            /open ID        switch to conversation ID
  /paste            a multi-line message (end with a line '.')
  /export [FILE]    this conversation as Markdown   /quit           reflect and leave (also Ctrl-D)
memory
  /recall QUERY     search memory and old chats     /remember TEXT  store a fact or preference now
  /mem QUERY        matching memories with their ids
  /forget ID        retire a memory                 /good  /bad     your verdict on the last answer
  /reflect          reflect on this conversation    /evolve         consolidate memory now (--dry-run: preview)
  /doctor           health checks: models, GPU, index, code checkout (read-only)
  /context          what the last prompt held: each block's size and what the token budget cut
  /done [C2|text]   mark a commitment done (no argument: list the open ones)
project (the directory chat was started in, or --dir)
  /diff             what kgirl changed this session /undo           take back its last change
  /auto on|off      apply edits without asking      /allow CMD      let kgirl run CMD without asking
  /verify CMD       the command that proves a swarm's change (for the task tool)
  /apply            write the last swarm's verified diff into the project
making things
  /build            spec -> tested code (paste the spec, end with a line '.')
  /accept [note]    keep the last build as a learned exemplar
  /write BRIEF      long-form text                  /tools          what kgirl can call
  /write --resume N continue draft N                /drafts         this conversation's drafts
workstation (always active unless --no-desktop)
  /app NAME         launch a desktop app (e.g. spotify, firefox, dolphin)
  /media [ACTION]   control playback: play, pause, toggle, next, previous, status
  /vol [N|up|down]  check or set audio volume (or mute / unmute)
  /sh CMD           run a workstation command (asks first unless --yes or /allow)
  /exec [full|guarded] toggle full user-level execution permissions
  /cd PATH          attach/switch active workspace and working directory
  /git [SUB ...]    run git status/diff/log/branch/worktree (or approved git op)
  /sessions [scan|msg ID TEXT]  inspect & coordinate with active Claude/Codex/Antigravity sessions
models, weights & quants
  /model [SPEC]     list or switch model (e.g. /model qwen2.5-coder:1.5b role=chat quant=Q8_0)
  /weights [PATH Q] list or load TA-ULS weights & quant (e.g. /weights active int8_outlier | dense | int4_outlier)
  /quant [QUANT]    switch quantization on current model/weights (dense, int8_outlier, int4_outlier, low_rank_svd, Q4_K_M, Q8_0)
  /situation [NAME] route to a situation preset (fast, light, code, reason, deep, chat, tauls, tauls-dense, tauls-int4, cloud)
subsystems & synthesis
  /nexus [status|trajectories|reason GOAL|learn]  unified Nexus cockpit, System-1/2 reasoning & gated learning
  /efl [verify|trajectories Q|coherence]          EFL v2.0 L0 checks (E01-E12), trajectories & Kuramoto coherence
  /helix [status|verify]                          inspect HELIX-9 durable state store
  /holo [status|verify]                           inspect Holo provenance matrix store
  /run SUB [ACT] [ARG]                            run any CPU-only subsystem action (e.g. /run ecse ac8_demo)"""


def add_parsers(sub) -> None:
    p = sub.add_parser("doctor", help="read-only local health check: Ollama, models, GPU, index, code, MCP, pytest")
    p.add_argument("--json", action="store_true", help="machine-readable report")
    p = sub.add_parser("chat", help="talk with kgirl: remembers, uses tools, works in your project, learns from "
                                    "your reactions")
    p.add_argument("message", nargs="*", help="one message, then exit (omit for an interactive session)")
    p.add_argument("--new", action="store_true", help="start a new conversation instead of resuming the latest")
    p.add_argument("--conv", type=int, help="resume conversation ID")
    p.add_argument("--quiet", action="store_true", help="hide tool and memory events")
    p.add_argument("--dir", help="project directory kgirl may read and (with your approval) change; "
                                 "default: the current directory")
    p.add_argument("--no-workspace", action="store_true", help="no file or command tools, only indexed repos and memory")
    p.add_argument("--no-desktop", action="store_true", help="disable desktop app, media, volume, and host command tools")
    p.add_argument("--yes", action="store_true", help="apply kgirl's file edits without asking (they stay undoable)")
    p.add_argument("--full-exec", action="store_true", help="grant kgirl user-level shell/git/dev execution permissions (secrets still shielded)")
    p.add_argument("--model", help="override the initial chat model (e.g. qwen2.5-coder:1.5b, deepseek-r1-distill-7b)")
    p.add_argument("--weights", help="override with local TA-ULS weights dir or .pt checkpoint (e.g. active, runs/tauls/.../best.pt)")
    p.add_argument("--quant", help="select quantization (dense, int8_outlier, int4_outlier, low_rank_svd, Q4_K_M, Q8_0)")
    p.add_argument("--situation", help="start in a named situation preset (fast, light, code, reason, deep, tauls, tauls-dense, tauls-int4)")
    p.add_argument("--verify", help="command that proves a code change, e.g. 'python3 -m pytest -q' (for the task tool)")
    p = sub.add_parser("build", help="spec -> tested Python module (tests first, samples, agreement, repair)")
    p.add_argument("spec", help="spec file, or - for stdin")
    p.add_argument("-o", "--out", help="write the module here (and its agreed tests beside it as test_<name>*.py)")
    p.add_argument("-n", type=int, default=6, help="implementations to sample (default 6)")
    p.add_argument("-k", type=int, default=3, help="independent test suites (default 3)")
    p.add_argument("-r", "--repair-rounds", type=int, default=2, help="targeted repair rounds (default 2)")
    p.add_argument("--explain", action="store_true",
                   help="show generated suites, candidate votes, repair steps, and why the winner won")
    p.add_argument("--repo", help="indexed Atlas repository name when building against existing repo files")
    p.add_argument("--context", action="append", default=[],
                   help="existing repo path (with --repo) or local file to build against (may be repeated)")
    p.add_argument("--accept", action="store_true", help="store the result as an active exemplar right away")
    p.add_argument("--no-exemplars", action="store_true", help="build without recalling Soup exemplars")
    p.add_argument("--allow-io", action="store_true", help="the spec needs file access: don't drop candidates for it")
    p.add_argument("--edit", help="existing Python file to edit from the spec (outputs a unified diff for review, never applied)")
    p.add_argument("--tests", action="append", default=[],
                   help="existing test file to run in --edit mode (may be repeated; auto-discovered if omitted)")
    p.add_argument("--strict", action="store_true", help="lint the spec before sampling and stop early on warnings")
    p.add_argument("--budget-s", type=float, default=None, help="wall-clock/GPU budget in seconds for sampling and repair")
    p = sub.add_parser("write", help="long-form writing: outline, draft by section, critique, revise; every draft "
                                     "is kept and can be resumed")
    p.add_argument("brief", nargs="?", help="what to write, or @file to read the brief from a file")
    p.add_argument("-w", "--words", type=int, help="total length; each section gets a share, and a section far "
                                                   "off its share is revised")
    p.add_argument("-o", "--out")
    p.add_argument("--no-revise", action="store_true")
    p.add_argument("--resume", type=int, metavar="ID", help="continue draft ID where it stopped (see --list)")
    p.add_argument("--list", action="store_true", help="list saved drafts, newest first")
    p.add_argument("--conv", type=int, help="keep the draft in conversation ID (default: the latest one)")
    p = sub.add_parser("evolve", help="consolidate: reflect, curate habits, rewrite the user profile")
    p.add_argument("--dataset", help="also export approved exchanges as chat JSONL for fine-tuning")
    p.add_argument("--dry-run", action="store_true", help="report what would be promoted, retired or rewritten; "
                                                          "change nothing")
    p = sub.add_parser("convo", help="conversation history")
    cs = p.add_subparsers(dest="convo_cmd", required=True)
    cs.add_parser("list")
    q = cs.add_parser("show")
    q.add_argument("id", type=int)
    q = cs.add_parser("search")
    q.add_argument("query")
    q = cs.add_parser("export", help="one conversation as Markdown")
    q.add_argument("id", type=int)
    q.add_argument("-o", "--out")
    q = cs.add_parser("delete", help="delete a conversation, its summary and the proposals only it supported")
    q.add_argument("id", type=int)
    q = cs.add_parser("done", help="mark a commitment of a conversation done (its label, e.g. C2, or a piece of its text)")
    q.add_argument("id", type=int)
    q.add_argument("which")
    p = sub.add_parser("console", help="local web console: chat, specialists, memory, atlas, forge, vitals, matrix, "
                                       "services — one live surface over the whole harness")
    p.add_argument("--port", type=int, default=8765, help="localhost port (default 8765)")
    p.add_argument("--dir", help="project directory kgirl may read and (with your approval) change")
    p.add_argument("--no-workspace", action="store_true", help="no file or command tools, only indexed repos and memory")
    p.add_argument("--no-desktop", action="store_true", help="disable desktop app, media, volume, and host command tools")
    p.add_argument("--yes", action="store_true", help="apply kgirl's file edits without asking (they stay undoable)")
    p.add_argument("--full-exec", action="store_true", help="grant kgirl user-level shell/git/dev execution permissions (secrets still shielded)")
    p.add_argument("--model", help="override the initial chat model")
    p.add_argument("--weights", help="override with local TA-ULS weights dir or .pt checkpoint")
    p.add_argument("--quant", help="select quantization (dense, int8_outlier, int4_outlier, low_rank_svd, Q4_K_M, Q8_0)")
    p.add_argument("--situation", help="start in a named situation preset")
    p = sub.add_parser("ui", help="terminal front end: chat | status, jobs and code search (needs textual)")
    p.add_argument("--dir", help="project directory kgirl may read and (with your approval) change")
    p.add_argument("--no-workspace", action="store_true", help="no file or command tools, only indexed repos and memory")
    p.add_argument("--no-desktop", action="store_true", help="disable desktop app, media, volume, and host command tools")
    p.add_argument("--yes", action="store_true", help="apply kgirl's file edits without asking (they stay undoable)")
    p.add_argument("--full-exec", action="store_true", help="grant kgirl user-level shell/git/dev execution permissions (secrets still shielded)")
    p.add_argument("--model", help="override the initial chat model")
    p.add_argument("--weights", help="override with local TA-ULS weights dir or .pt checkpoint")
    p.add_argument("--quant", help="select quantization (dense, int8_outlier, int4_outlier, low_rank_svd, Q4_K_M, Q8_0)")
    p.add_argument("--situation", help="start in a named situation preset")
    p.add_argument("--new", action="store_true", help="start a new conversation instead of resuming the latest")
    p.add_argument("--conv", type=int, help="resume conversation ID")


def run(a, args) -> int | None:
    """Handle a mind verb; None means `args.cmd` isn't one."""
    if args.cmd not in VERBS:
        return None
    if args.cmd == "ui":
        from .ui import run as run_ui
        return run_ui(a, args)
    if args.cmd == "console":
        import os
        from .console import serve
        if getattr(args, "no_desktop", False):
            os.environ["KGIRL_NO_DESKTOP"] = "1"
        if getattr(args, "full_exec", False):
            os.environ["KGIRL_USER_EXEC"] = "1"
        if any(getattr(args, k, None) for k in ("model", "weights", "quant", "situation")):
            a.router.use_model(
                model=getattr(args, "model", None),
                weights=getattr(args, "weights", None),
                quant=getattr(args, "quant", None),
                situation=getattr(args, "situation", None),
                role="chat",
            )
        root = None
        if not args.no_workspace:
            cand = Path(args.dir).expanduser() if args.dir else Path.cwd()
            if cand.resolve() not in (Path.home().resolve(), Path(cand.anchor)):
                root = cand
        return serve(a, port=args.port, workspace_root=root, auto_edit=args.yes)
    from .mind import Mind
    try:
        if any(getattr(args, k, None) for k in ("model", "weights", "quant", "situation")):
            a.router.use_model(
                model=getattr(args, "model", None),
                weights=getattr(args, "weights", None),
                quant=getattr(args, "quant", None),
                situation=getattr(args, "situation", None),
                role="chat",
            )
        mind = Mind(a, workspace=_workspace(args), verify_cmd=_argv(getattr(args, "verify", None)),
                    desktop=_desktop(args))
    except ValueError as exc:
        print(f"kgirl: {exc}", file=sys.stderr)
        return 2
    try:
        if args.cmd == "chat":
            return _chat(mind, args)
        if args.cmd == "build":
            return _build(mind, args)
        if args.cmd == "write":
            return _write(mind, args)
        if args.cmd == "evolve":
            from .mind import evolve
            from .mind.evolve import preview
            rep = (preview(a.soup, a.curator, mind.store, args.dataset) if args.dry_run
                   else evolve(mind._llm_text, a.soup, a.curator, mind.store, args.dataset))
            print(rep.render(a.soup))
            return 0
        return _convo(mind, args)
    finally:
        mind.store.close()


def _argv(command: str | None) -> list[str] | None:
    return shlex.split(command) if command and command.strip() else None


def _workspace(args):
    """The project directory for a chat: --dir, else the current directory unless that is the home folder
    or the filesystem root (too broad to hand to an agent)."""
    if args.cmd != "chat" or args.no_workspace:
        return None
    from .mind.workspace import Workspace
    root = Path(args.dir).expanduser() if args.dir else Path.cwd()
    if not args.dir and root.resolve() in (Path.home().resolve(), Path(root.anchor)):
        return None
    interactive = sys.stdin.isatty() and not args.message
    from .mind.desktop import user_exec_enabled
    full_exec = bool(getattr(args, "full_exec", False)) or user_exec_enabled()
    return Workspace(root, confirm=_confirm if interactive else None, auto_edit=args.yes,
                     notify=None if args.quiet else lambda text: print(f"  · {text}", file=sys.stderr, flush=True),
                     full_exec=full_exec)


def _desktop(args):
    """Workstation controller for `kgirl chat`: works even from `~` where no code workspace is attached."""
    if args.cmd != "chat" or getattr(args, "no_desktop", False):
        return None
    from .mind.desktop import DesktopController
    cwd = Path(args.dir).expanduser() if getattr(args, "dir", None) else Path.cwd()
    interactive = sys.stdin.isatty() and not getattr(args, "message", None)
    return DesktopController(
        confirm=_confirm if interactive else None,
        auto_approve=bool(getattr(args, "yes", False)),
        full_exec=True if getattr(args, "full_exec", False) else None,
        cwd=cwd,
        notify_cb=None if getattr(args, "quiet", False) else lambda text: print(f"  · {text}", file=sys.stderr, flush=True),
    )


def _confirm(question: str, detail: str) -> bool:
    """Ask the person at the terminal. Anything but y/yes is a no."""
    print(f"\n{detail.rstrip()}", file=sys.stderr)
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        return False


def _history(home: Path):
    """Line editing and a persistent input history when readline exists. Returns the function that saves it."""
    try:
        import readline
    except ImportError:
        return lambda: None
    path = str(home / "chat_history")
    try:
        readline.read_history_file(path)
    except OSError:
        pass
    readline.set_history_length(2000)

    def save() -> None:
        try:
            readline.write_history_file(path)
        except OSError:
            pass
    return save


def _read_block(hint: str) -> str:
    print(f"{hint}; end with a line containing only '.'", file=sys.stderr)
    lines = []
    while True:
        try:
            ln = input()
        except (EOFError, KeyboardInterrupt):
            break
        if ln.strip() == ".":
            break
        lines.append(ln)
    return "\n".join(lines)


# ---------------------------------------------------------------------- chat

def _chat(mind, args) -> int:
    if args.conv and not mind.store.get(args.conv):
        print(f"no conversation #{args.conv} (see `convo list`)", file=sys.stderr)
        return 1
    conv = args.conv or (mind.start() if args.new else mind.resume())
    event = (lambda m: None) if args.quiet else (lambda m: print(f"  · {m}", file=sys.stderr, flush=True))
    out = lambda piece: print(piece, end="", flush=True)  # noqa: E731
    if args.message:
        mind.background = False      # a reflection that is due runs before the process exits, not in a thread
        mind.chat(conv, " ".join(args.message), on_text=out, on_event=event)
        return 0
    save_history = _history(mind.a.home)
    c = mind.store.get(conv)
    where = f" · {mind.workspace.root}" if mind.workspace else ""
    print(f"kgirl · conversation #{conv}{' · ' + c.title if c and c.title else ''}{where} · /help for commands",
          file=sys.stderr)
    if c and c.summary:
        print(f"  (so far: {c.summary[:300]})", file=sys.stderr)
    while True:
        try:
            line = input("\n› ").strip()
        except EOFError:
            print(file=sys.stderr)
            break
        except KeyboardInterrupt:
            print("\n  (Ctrl-D or /quit to leave)", file=sys.stderr)
            continue
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, rest = line[1:].partition(" ")
            if cmd in ("quit", "exit", "q"):
                break
            if cmd == "paste":
                line = _read_block("paste your message")
                if not line.strip():
                    continue
            else:
                try:
                    conv = _slash(mind, conv, cmd, rest.strip(), event)
                except Exception as exc:  # noqa: BLE001 - keep the session alive
                    print(f"(error: {exc})", file=sys.stderr)
                continue
        try:
            print()
            mind.chat(conv, line, on_text=out, on_event=event)
        except KeyboardInterrupt:
            print("\n  (interrupted; your message is kept, the answer is not)", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001 - keep the session alive
            print(f"\n(error: {exc})", file=sys.stderr)
    save_history()
    print("  · reflecting before exit…", file=sys.stderr)
    try:
        mind.end(conv)
    except KeyboardInterrupt:
        print("  · reflection skipped", file=sys.stderr)
    return 0


def _slash(mind, conv: int, cmd: str, rest: str, event) -> int:
    a, ws, dk = mind.a, mind.workspace, getattr(mind, "desktop", None)
    no_ws = "no project directory is attached (start chat inside one, or pass --dir)"
    no_dk = "desktop workstation tools are disabled (--no-desktop)"
    if cmd == "new":
        mind.end(conv)
        conv = mind.start(rest)
        print(f"new conversation #{conv}")
    elif cmd == "list":
        for c in mind.store.list(15):
            print(f"#{c.id:<5} {c.title or '(untitled)':<40} {c.summary[:80]}")
    elif cmd == "open" and rest.isdigit() and mind.store.get(int(rest)):
        conv = int(rest)
        print(mind.recap(conv))
    elif cmd == "recap":
        print(mind.recap(conv))
    elif cmd == "export":
        text = mind.store.transcript(conv)
        if rest:
            Path(rest).expanduser().write_text(text, encoding="utf-8")
            print(f"wrote {rest}")
        else:
            print(text)
    elif cmd == "recall":
        print(mind.call_tool("recall", {"query": rest}, event))
    elif cmd == "remember" and rest:
        fid = a.remember(rest, kind="preference" if rest.lower().startswith(("i ", "always", "never", "don")) else "fact",
                         tags="conversation")
        print(f"remembered #{fid}")
    elif cmd == "mem" and rest:
        hits = a.soup.similar(rest, limit=10)
        for f, _ in hits:
            print(f"#{f.id:<5} {f.status:<7} {f.kind:<11} u={f.utility:.2f}  {f.text[:110]}")
        if not hits:
            print("no memory matches")
    elif cmd == "forget" and rest.isdigit():
        frag = a.soup.get(int(rest))
        if frag is None:
            print(f"no memory #{rest}")
        else:
            a.soup.set_status(frag.id, "retired", "forgotten by the user")
            print(f"retired #{frag.id}: {frag.text[:100]}")
    elif cmd in ("good", "bad"):
        print(mind.feedback(conv, "positive" if cmd == "good" else "negative"))
    elif cmd == "reflect":
        ref = mind.reflector.reflect(conv, force=True)
        print(f"summary: {ref.summary}\nproposed: {ref.proposed}" if ref else "nothing new to reflect on")
    elif cmd == "evolve":
        from .mind import evolve
        from .mind.evolve import preview
        rep = preview(a.soup, a.curator, mind.store) if rest == "--dry-run" else evolve(
            mind._llm_text, a.soup, a.curator, mind.store)
        print(rep.render(a.soup))
    elif cmd == "doctor":
        print(mind.doctor())
    elif cmd == "context":
        print(mind.context_report(conv))
    elif cmd == "done":
        if rest:
            print(mind.close_commitment(conv, rest))
        else:
            c = mind.store.get(conv)
            owed = c.open_commitments if c else []
            print("\n".join(f"{x.label} {x.who + ': ' if x.who else ''}{x.text}" for x in owed)
                  or "no open commitments in this conversation")
    elif cmd == "tools":
        for t in mind.tools().values():
            print(f"{t.name:<12} {t.help}")
    elif cmd == "diff":
        print((ws.diff() or "kgirl has changed nothing in this session") if ws else no_ws)
    elif cmd == "undo":
        print(ws.undo() if ws else no_ws)
    elif cmd == "auto" and rest in ("on", "off"):
        on = rest == "on"
        if ws:
            ws.auto_edit = on
        if dk:
            dk.auto_approve = on
        if ws:
            print(f"edits now apply {'without asking (still undoable with /undo)' if on else 'only after you approve them'}")
        elif dk:
            print(f"workstation commands now {'run without asking' if on else 'ask before running'}")
        else:
            print(no_ws)
    elif cmd == "allow" and rest:
        if ws:
            argv = ws.allow(rest)
            if dk:
                dk.allow(rest)
            print(f"kgirl may now run: {shlex.join(argv)}")
        elif dk:
            print(f"kgirl may now run on this workstation: {shlex.join(dk.allow(rest))}")
        else:
            print(no_ws)
    elif cmd == "app":
        print(dk.open_app(rest) if (dk and rest) else ("/app NAME (e.g. /app spotify)" if dk else no_dk))
    elif cmd == "media":
        print(dk.media(rest or "status") if dk else no_dk)
    elif cmd == "vol":
        if not dk:
            print(no_dk)
        elif not rest or rest.lower() == "status":
            print(dk.volume("status"))
        elif rest.lower() in ("up", "down", "mute", "unmute", "toggle", "toggle_mute"):
            print(dk.volume(rest.lower()))
        else:
            print(dk.volume("set", float(rest.rstrip("%"))))
    elif cmd == "sh":
        print(dk.host_run(rest) if (dk and rest) else ("/sh COMMAND" if dk else no_dk))
    elif cmd == "exec":
        val = rest.strip().lower()
        if not val or val == "status":
            cur = bool(getattr(dk, "full_exec", False) or getattr(ws, "full_exec", False))
            print(f"execution mode: {'full user-exec' if cur else 'guarded'} (/exec full | /exec guarded)")
        elif val in ("full", "on", "user", "true"):
            if dk:
                dk.full_exec = True
            if ws:
                ws.full_exec = True
            print("execution mode: full user-exec (shell operators, git/dev commands enabled; secrets still shielded)")
        elif val in ("guarded", "off", "safe", "false"):
            if dk:
                dk.full_exec = False
            if ws:
                ws.full_exec = False
            print("execution mode: guarded")
        else:
            print("/exec full|guarded|status")
    elif cmd == "cd":
        print(mind.attach_workspace(rest) if rest else f"cwd: {dk.cwd if dk else (ws.root if ws else Path.cwd())}")
    elif cmd == "git":
        if not dk:
            print(no_dk)
        else:
            parts = shlex.split(rest) if rest else ["status"]
            print(dk.git_op(action=parts[0], path=ws.root if ws else None, args=parts[1:]))
    elif cmd == "sessions":
        if not dk:
            print(no_dk)
        else:
            parts = shlex.split(rest) if rest else ["list"]
            act = parts[0].lower()
            if act in ("msg", "message", "send") and len(parts) >= 3:
                print(dk.sessions("message", to=parts[1], message=" ".join(parts[2:])))
            elif act == "note" and len(parts) >= 2:
                print(dk.sessions("note", message=" ".join(parts[1:])))
            else:
                print(dk.sessions(act, project=parts[1] if len(parts) > 1 else None))
    elif cmd in ("model", "models", "weights", "quant", "situation"):
        print(mind._t_models(parse_model_slash(cmd, rest)))
    elif cmd == "efl":
        parts = rest.split(None, 1)
        act = parts[0].lower() if parts else "verify"
        extra = parts[1].strip() if len(parts) > 1 else ""
        print(mind._t_efl({"action": act, "query": extra}))
    elif cmd == "nexus":
        parts = rest.split(None, 1)
        act = parts[0].lower() if parts else "status"
        extra = parts[1].strip() if len(parts) > 1 else ""
        dry = "--live" not in extra.split()
        print(mind._t_nexus({"action": act, "goal": extra, "dry_run": dry}))
    elif cmd == "helix":
        from .helix.store import DB_NAME as HELIX_DB, StateStore

        act = (rest.strip().lower() or "status")
        if not (a.home / HELIX_DB).is_file():      # opening the store would create an empty one
            print(f"HELIX-9 store ({a.home / HELIX_DB}): none yet (`kgirl helix run ...` creates it)")
            return conv
        with StateStore(a.home) as st:
            if act == "verify":
                print(st.verify())
            else:
                sess = st.sessions()
                print(f"HELIX-9 store ({a.home / HELIX_DB}): {len(sess)} session(s) — {', '.join(sess[:10]) or 'none'}")
    elif cmd == "holo":
        from .holo.store import DB_NAME as HOLO_DB, HoloStore

        act = (rest.strip().lower() or "status")
        if not (a.home / HOLO_DB).is_file():       # opening the store would create an empty one
            print(f"Holo store ({a.home / HOLO_DB}): not built yet (`kgirl holo build`)")
            return conv
        with HoloStore(a.home) as hs:
            print(hs.verify() if act == "verify" else hs.status())
    elif cmd == "run":
        from .console.capabilities import run_subsystem_action

        parts = rest.split(None, 2)
        if not parts:
            print("/run SUBSYSTEM [ACTION] [ARG]  (e.g. /run efl verify · /run ecse ac8_demo · /run nexus status)")
        else:
            class _MiniConsole:
                def __init__(self, assistant, workspace, desktop):
                    self.a = assistant
                    self.workspace = workspace
                    self.desktop = desktop
                    self.retriever = None

            sub = parts[0]
            act = parts[1] if len(parts) > 1 else "status"
            extra = parts[2].strip() if len(parts) > 2 else ""
            params = {}
            if extra:
                if sub.lower() in ("nexus", "harness_nexus") and act.lower() == "reason":
                    params["goal"] = extra
                elif sub.lower() == "efl" and act.lower() == "trajectories":
                    params["query"] = extra
                else:
                    params["arg"] = extra
            out = run_subsystem_action(_MiniConsole(a, ws, dk), sub, act, params=params)
            print(out.get("render") or out)
    elif cmd == "verify":
        if rest:
            mind.verify_cmd = shlex.split(rest)
        print(f"verifier: {shlex.join(mind.verify_cmd)}" if mind.verify_cmd else
              "no verifier set; /verify python3 -m pytest -q (or your project's test command)")
    elif cmd == "apply":
        print(mind.apply_task())
    elif cmd == "build":
        explain = rest.strip() == "--explain"
        spec = _read_block("paste the spec")
        if not spec.strip():
            print("no spec given")
            return conv
        res = mind.builder(workers=4).build(spec, scope=mind.scope())
        mind.last_build = res
        print(res.explain() if explain else res.render())
        if res.code:
            print(f"\n```python\n{res.code}```\n(/accept to keep it as an exemplar kgirl learns from)")
        mind.store.append(conv, "tool", f"[build] {res.render()}\n{res.code}")
    elif cmd == "explain":
        if mind.last_build is None:
            print("no build in this session")
        else:
            print(mind.last_build.explain())
    elif cmd == "accept":
        if mind.last_build is None or not mind.last_build.code:
            print("no build in this session")
        else:
            fid = mind.builder().learn(mind.last_build, accepted=True, scope=mind.scope(), note=rest)
            print(f"stored exemplar #{fid}; future builds with similar specs will see it")
    elif cmd == "write" and rest:
        m = re.fullmatch(r"--resume\s+(\d+)", rest)
        resume = int(m.group(1)) if m else None
        try:
            d, art = mind.write(conv, "" if resume else rest, resume=resume, progress=event)
        except ValueError as exc:
            print(exc)
            return conv
        print(d.markdown())
        mind.store.append(conv, "tool", f"[write] {d.markdown()}")
        print(f"(draft #{art} saved; /write --resume {art} or `kgirl write --resume {art}` continues it)")
    elif cmd == "drafts":
        for art, _, title, where in mind.drafts(conv):
            print(f"#{art:<4} {title or '(untitled)':<40} {where}")
    else:
        print(CHAT_HELP)
    return conv


# ---------------------------------------------------------------------- build / write / convo

def _build(mind, args) -> int:
    """`kgirl build`, as one bus episode (so the metabolism sees CLI builds too)."""
    from .mind.mind import episode
    with episode(getattr(getattr(mind, "a", None), "bus", None), "build", 0, "build"):
        return _build_run(mind, args)


def _build_run(mind, args) -> int:
    from .atlas.secrets import secret_reason
    from .mind.build_spec import atlas_context

    spec = sys.stdin.read() if args.spec == "-" else Path(args.spec).read_text(encoding="utf-8")
    scope = getattr(args, "repo", None) or mind.scope()
    builder = mind.builder(n_impl=args.n, n_suites=args.k, repair_rounds=getattr(args, "repair_rounds", 2),
                           allow_io=args.allow_io, use_exemplars=not getattr(args, "no_exemplars", False))
    ctx_paths = getattr(args, "context", None) or []
    repo = getattr(args, "repo", None)
    context_text = ""
    extra_files: dict[str, str] = {}
    if ctx_paths:
        if repo:
            context_text, extra_files = atlas_context(mind.a.atlas, repo, ctx_paths)
        else:
            blocks: list[str] = []
            for p in ctx_paths:
                fp = Path(p).expanduser()
                raw = fp.read_text(encoding="utf-8")
                why = secret_reason(str(fp), raw)
                if why:
                    raise ValueError(f"{fp} looks like it holds a secret ({why})")
                blocks.append(f"# ---- {fp.name} ----\n```python\n{raw[:6000].rstrip()}\n```")
                if fp.suffix == ".py" and fp.name != "solution.py":
                    extra_files[fp.name] = raw
            if blocks:
                context_text = "EXISTING REPO CONTEXT:\n" + "\n\n".join(blocks)
    strict = bool(getattr(args, "strict", False))
    budget_s = getattr(args, "budget_s", None)
    edit_target = getattr(args, "edit", None)
    auto_atlas = mind.a.atlas if (edit_target or repo) else None
    if edit_target:
        res = builder.edit(spec, edit_target, tests=getattr(args, "tests", None) or (), scope=scope,
                           context=context_text, extra_files=extra_files, strict=strict, budget_s=budget_s,
                           atlas=auto_atlas, repo=repo)
        print(res.explain() if getattr(args, "explain", False) else res.render(), file=sys.stderr)
        if not res.diff:
            return 1
        print(res.diff, end="")
        return 0
    res = builder.build(spec, scope=scope, context=context_text, extra_files=extra_files,
                        strict=strict, budget_s=budget_s, atlas=auto_atlas, repo=repo)
    print(res.explain() if getattr(args, "explain", False) else res.render(), file=sys.stderr)
    if not res.code:
        return 1
    if args.out:
        written = res.write(args.out)
        print("wrote " + ", ".join(written), file=sys.stderr)
    else:
        print(res.code)
    fid = builder.learn(res, accepted=args.accept, scope=scope)
    print(f"exemplar #{fid} {'active' if args.accept else 'staged (kgirl soup promote ' + str(fid) + ' to keep it)'}",
          file=sys.stderr)
    return 0


def _write(mind, args) -> int:
    say = lambda m: print(f"  · {m}", file=sys.stderr, flush=True)  # noqa: E731
    if args.list:
        rows = mind.drafts(args.conv)
        for art, conv, title, where in rows:
            print(f"#{art:<4} conv #{conv:<4} {title or '(untitled)':<40} {where}")
        if not rows:
            print("no drafts yet")
        return 0
    if args.resume is None and not args.brief:
        print("kgirl: write needs a brief, or --resume ID to continue a draft (see --list)", file=sys.stderr)
        return 2
    if args.conv and not mind.store.get(args.conv):
        print(f"no conversation #{args.conv} (see `convo list`)", file=sys.stderr)
        return 1
    brief = ""
    if args.brief:
        brief = Path(args.brief[1:]).read_text(encoding="utf-8") if args.brief.startswith("@") else args.brief
    conv = 0 if args.resume is not None else (args.conv or mind.resume())      # a resumed draft keeps its own
    try:
        d, art = mind.write(conv, brief, args.words, revise=not args.no_revise, resume=args.resume, progress=say)
    except ValueError as exc:
        print(f"kgirl: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if mind.last_draft:
            print(f"\n  · interrupted; draft #{mind.last_draft} is saved: kgirl write --resume {mind.last_draft}",
                  file=sys.stderr)
        return 130
    say(f"draft #{art} saved ({d.progress()}); `kgirl write --resume {art}` continues it")
    if args.out:
        Path(args.out).write_text(d.markdown(), encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(d.markdown())
    return 0


def parse_model_slash(cmd: str, rest: str) -> dict:
    """Parse `/model`, `/weights`, `/quant`, or `/situation` arguments into `Mind._t_models` args."""
    tokens = shlex.split(rest) if rest.strip() else []
    if not tokens or tokens[0].lower() in ("list", "status"):
        return {"action": "list"}
    if tokens[0].lower() == "reset":
        return {"action": "reset", "role": tokens[1] if len(tokens) > 1 else "all"}
    args: dict = {"action": "use"}
    pos: list[str] = []
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            args[k.strip().lower()] = v.strip()
        else:
            pos.append(tok)
    if cmd == "situation":
        if pos and pos[0].lower() == "save":
            args["action"] = "save"
            if len(pos) > 1:
                args["situation"] = pos[1]
        elif pos:
            args["action"] = "situation"
            args["situation"] = pos[0]
            if len(pos) > 1 and "role" not in args:
                args["role"] = pos[1]
    elif cmd == "weights":
        if pos:
            args["weights"] = pos[0]
        if len(pos) > 1 and "quant" not in args:
            args["quant"] = pos[1]
        if len(pos) > 2 and "role" not in args:
            args["role"] = pos[2]
    elif cmd == "quant":
        if pos:
            args["quant"] = pos[0]
        if len(pos) > 1 and "model" not in args and "weights" not in args:
            if pos[1] == "active" or pos[1].endswith(".pt") or "/" in pos[1]:
                args["weights"] = pos[1]
            else:
                args["model"] = pos[1]
        if "model" not in args and "weights" not in args:
            if str(args.get("quant", "")).lower() in ("dense", "int8_outlier", "int4_outlier", "low_rank_svd", "int8", "int4", "svd", "auto", "packed"):
                args["weights"] = "active"
    else:
        if pos:
            first = pos[0]
            if first in ("fast", "light", "code", "reason", "deep", "tauls", "tauls-quant", "tauls-dense", "tauls-int4", "tauls-int8", "tauls-svd", "cloud"):
                args["action"] = "situation"
                args["situation"] = first
            else:
                args["model"] = first
        if len(pos) > 1 and "quant" not in args and "role" not in args:
            second = pos[1]
            if second in ("chat", "smith", "build", "jev", "scout", "all"):
                args["role"] = second
            else:
                args["quant"] = second
    return args


def _convo(mind, args) -> int:
    s = mind.store
    if args.convo_cmd == "list":
        for c in s.list(50):
            print(f"#{c.id:<5} turns={s.count(c.id):<4} {c.title or '(untitled)':<40} {c.summary[:90]}")
    elif args.convo_cmd == "show":
        print(mind.recap(args.id))
        for art, _, title, where in mind.drafts(args.id):
            print(f"draft #{art}: {title or '(untitled)'} ({where})")
        print()
        for t in s.turns(args.id):
            print(f"[{t.role}] {t.content}\n")
    elif args.convo_cmd == "search":
        for t in s.search(args.query, limit=20):
            print(f"#{t.conv_id} {t.role}: {' '.join(t.content.split())[:160]}")
    elif args.convo_cmd == "export":
        text = s.transcript(args.id)
        if not text:
            print(f"no conversation #{args.id}", file=sys.stderr)
            return 1
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"wrote {args.out}", file=sys.stderr)
        else:
            print(text)
    elif args.convo_cmd == "delete":
        print(mind.forget(args.id))
    elif args.convo_cmd == "done":
        if not s.get(args.id):
            print(f"no conversation #{args.id}", file=sys.stderr)
            return 1
        print(mind.close_commitment(args.id, args.which))
    return 0
