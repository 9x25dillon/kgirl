"""The textual app behind `kgirl ui`. Imported only after `textual` is known to be installed.

Left: chat (resumes the latest conversation of this workspace). Right: status, the job tray and code
search. Every model call runs as a console job; the app is one more client of the console Hub, so chat
deltas, job progress, workspace notices and approval requests all arrive on the same queue the web
console's SSE stream reads. Approvals open a modal: kgirl asks before it edits or runs anything.
"""

from __future__ import annotations

import colorsys
import json
import os
import queue
import re
import shutil
import subprocess
import time
from pathlib import Path

from rich.markdown import Markdown
from rich.markup import escape
from rich.segment import Segment
from rich.text import Text
from textual import events, on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.strip import Strip
from textual.widgets import Button, Footer, Input, RichLog, Static, TextArea

from ..console.core import audit_line, budget_line, related_line

LOGO = [
    "██╗  ██╗ ██████╗ ██╗██████╗ ██╗     ",
    "██║ ██╔╝██╔════╝ ██║██╔══██╗██║     ",
    "█████╔╝ ██║  ███╗██║██████╔╝██║     ",
    "██╔═██╗ ██║   ██║██║██╔══██╗██║     ",
    "██║  ██╗╚██████╔╝██║██║  ██║███████╗",
    "╚═╝  ╚═╝ ╚═════╝ ╚═╝╚═╝  ╚═╝╚══════╝",
]
SMALL_LOGO = "▌k g i r l▐"
NARROW = 100            # columns below which the panes stack
LIVE_LINES = 10         # the live strip shows the newest lines of a streaming answer
STUCK_S = 120.0         # a running job silent this long is flagged, as in the console tray
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
LONG_PASTE = 1000       # a one-line paste longer than this also opens the compose editor

HELP = """[b]conversation[/b]
  [cyan]/new[/] \\[title]     start a new conversation      [cyan]/list[/]          recent conversations
  [cyan]/open[/] ID         switch to conversation ID     [cyan]/find[/] words    search past messages
  [cyan]/recap[/]           what this conversation is about
  [cyan]/ask[/] QUESTION    one-shot answer from your indexed repos (not saved to the conversation)
  [cyan]/good[/] [cyan]/bad[/]       your verdict on the last answer
  [cyan]/rules[/]           your standing rules (the rules check enforces them on answers)
  [cyan]/context[/]         what the last prompt held, and what the budget cut
[b]project[/b] (the directory kgirl ui was started in, or --dir)
  [cyan]/diff[/]            what kgirl changed this session   [cyan]/undo[/]   take back its last change
  [cyan]/auto[/] on|off     apply edits without asking         [cyan]/ws[/]     workspace details
  [cyan]/apply[/]           write the last task's verified diff into the project
  [cyan]/verify[/] CMD      the command that proves a task's change    [cyan]/allow[/] CMD  run CMD without asking
[b]workstation & sessions[/b]
  [cyan]/app[/] NAME        launch a desktop app (e.g. spotify, firefox)   [cyan]/media[/] \\[play|pause|next|status]
  [cyan]/vol[/] \\[N|up|down|mute]   check or adjust system audio volume      [cyan]/sh[/] CMD   run workstation command
  [cyan]/exec[/] \\[full|guarded]    toggle full user-level execution         [cyan]/cd[/] PATH  switch workspace/cwd
  [cyan]/git[/] \\[status|diff|log|worktree|...]  inspect or run git          [cyan]/sessions[/] \\[list|scan|msg ID TEXT]
[b]models, weights & quants[/b]
  [cyan]/model[/] \\[NAME]    list or switch model (e.g. /model qwen2.5-coder:1.5b role=chat quant=Q8_0)
  [cyan]/weights[/] \\[PATH Q] load TA-ULS weights & quant (/weights active int8_outlier|dense|int4_outlier)
  [cyan]/quant[/] \\[QUANT]   switch quant (dense, int8_outlier, int4_outlier, low_rank_svd, Q4_K_M, Q8_0)
  [cyan]/situation[/] \\[NAME] route by situation (fast, light, code, reason, deep, tauls, tauls-dense, cloud)
[b]jobs[/b]
  [cyan]/task[/] GOAL       sandboxed specialists work a goal (then /apply)
  [cyan]/build[/] SPEC      spec -> tested code (SPEC inline, or @file, or ctrl+o then ctrl+b)
  [cyan]/explain[/]         the latest build's votes: suites, candidates, repairs, why the winner won
  [cyan]/write[/] BRIEF     long-form writing    [cyan]/drafts[/]  saved drafts    [cyan]/resume[/] N  continue draft N
  [cyan]/helix[/] TASK      a HELIX-9 run      [cyan]/jobs[/]  all jobs
  [cyan]/job[/] \\[N|ID] \\[open|raw|copy|save PATH|cancel]   inspect, copy, or save full job output
[b]repo & capabilities (UI v2)[/b]
  [cyan]/caps[/]            truthful live capabilities, permissions, routes, deps & training-safe status
  [cyan]/repo[/] \\[query]   browse the 4-layer whole-repo integration map and available subsystem actions
  [cyan]/run[/] SUB \\[ACT]  run a CPU-only subsystem action as a durable job (e.g. /run ecse ac8_demo)
  [cyan]/efl[/] \\[verify|trajectories Q|coherence]  run EFL v2.0 L0 checks or query research trajectories
  [cyan]/nexus[/] \\[status|trajectories|reason GOAL] unified cockpit & System-1/2 intuitive reasoning
  [cyan]/tools[/]           list bundled standalone tools (pocket, rescue, web, helix_kernel)
[b]view[/b]
  [cyan]/s[/] words         search code        [cyan]/events[/]  show or hide tool and memory events
  [cyan]/code[/]            is the running code still the code on disk?    [cyan]/doctor[/]  health checks
  [cyan]/md[/] on|off       render answers as Markdown (on)
  [cyan]/paste[/]           a multi-line message or spec (also ctrl+o; pasting several lines opens it too)
  [cyan]/copy[/] \\[all]       copy kgirl's last answer (or the whole chat pane) to the clipboard
  [cyan]/clear[/]           clear the chat pane   [cyan]/help[/]  this text   [cyan]/quit[/]
[b]keys[/b]  ctrl+f search · ctrl+l chat · ctrl+o compose · ctrl+n new chat · ctrl+r refresh · f1 or ? help · ctrl+q quit
[b]copy[/b]  drag over the chat or search results to select (copied when you let go; ctrl+c copies again)
      · ctrl+y copies the selection, or kgirl's last answer · shift+drag uses the terminal's own selection"""


def system_copy(text: str) -> bool:
    """Put `text` on the desktop clipboard with wl-copy / xclip / xsel / pbcopy, whichever exists. Textual's own
    copy is an OSC 52 escape, which many terminals ignore. KGIRL_UI_NO_CLIPBOARD=1 turns this off (tests)."""
    if os.environ.get("KGIRL_UI_NO_CLIPBOARD"):
        return False
    tools = []
    if os.environ.get("WAYLAND_DISPLAY"):
        tools.append(["wl-copy"])
    if os.environ.get("DISPLAY"):
        tools += [["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]
    tools.append(["pbcopy"])
    for cmd in tools:
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode("utf-8"), stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=3, check=True)
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


class SelectableLog(RichLog):
    """A RichLog whose text can be selected with the mouse and copied. Plain RichLog keeps its lines as
    pre-rendered strips and offers no selection, so this adds what textual's `Log` does: offsets on each
    rendered line (so a drag maps to text), the selected span highlighted, and `get_selection`."""

    ALLOW_SELECT = True

    def get_selection(self, selection):
        text = "\n".join(strip.text.rstrip() for strip in self.lines)
        return selection.extract(text), "\n"

    def selection_updated(self, selection) -> None:
        self._line_cache.clear()
        self.refresh()

    def _render_line(self, y: int, scroll_x: int, width: int) -> Strip:
        if y >= len(self.lines):
            return Strip.blank(width, self.rich_style)
        selection = self.text_selection
        span = selection.get_span(y) if selection is not None else None
        if span is None:
            line = super()._render_line(y, scroll_x, width)
        else:
            strip = self.lines[y]
            start, end = span
            end = strip.cell_length if end == -1 else min(end, strip.cell_length)
            if end > start:
                before, picked, after = strip.divide([start, end, strip.cell_length])[:3]
                style = self.screen.get_component_rich_style("screen--selection")
                picked = Strip(Segment.apply_style(picked, post_style=style), picked.cell_length)
                strip = Strip.join([before, picked, after])
            line = strip.crop_extend(scroll_x, scroll_x + width, self.rich_style)
        return line.apply_offsets(scroll_x, y)


class KInput(Input):
    """An Input that does not lose long pastes. A one-line Input keeps only the first line of a paste, so a
    paste with line breaks (or a very long one) is handed to the app as `LongPaste` (with what was already
    typed in front) when `long_paste` is on; the app opens the compose editor with all of it. With it off,
    line breaks become spaces, so a paste into the search box keeps all of its words."""

    class LongPaste(Message):
        def __init__(self, text: str):
            super().__init__()
            self.text = text

    def __init__(self, *args, long_paste: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.long_paste = long_paste

    def _on_paste(self, event: events.Paste) -> None:
        text = (event.text or "").replace("\r\n", "\n").replace("\r", "\n")
        multi = "\n" in text.strip("\n")
        if self.long_paste and (multi or len(text) > LONG_PASTE):
            event.stop()
            event.prevent_default()        # Input's own handler would keep only the first line
            self.post_message(self.LongPaste(self.value + text))
            self.value = ""
        elif multi:
            event.stop()
            event.prevent_default()
            self.insert_text_at_cursor(" ".join(text.split()))
        # otherwise Input's own handler runs next and inserts it as is


def rainbow(line: str, phase: float, spread: float = 0.022, sat: float = 0.75, val: float = 1.0) -> Text:
    out = Text()
    for i, ch in enumerate(line):
        if ch == " ":
            out.append(ch)
            continue
        r, g, b = colorsys.hsv_to_rgb((phase + i * spread) % 1.0, sat, val)
        out.append(ch, style=f"bold #{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}")
    return out


def rules_chips(meta: dict) -> Text | None:
    """The console's rules chips, as one line: revised (yellow) and still broken (red)."""
    hits, left = meta.get("rules_hits") or [], meta.get("rules_left") or []
    if not hits and not left:
        return None
    t = Text("  ")
    if hits:
        t.append(f" rules check: revised ({', '.join(hits)}) ", style="black on #e0af68")
        t.append(" ")
    if left:
        t.append(f" rules check: still breaks {', '.join(left)} ", style="white on #c0392b")
    return t


def meta_lines(meta: dict) -> list[Text]:
    """The dim lines under an answer: the prompt budget, earlier conversations pulled in (and why), and the
    workspace audit of the tool calls behind it. Each part is optional; older turns have none of them."""
    out = []
    budget = meta.get("budget")
    if isinstance(budget, dict) and budget:
        out.append(Text("  " + budget_line(budget) + " · /context", style="dim"))
    related = [r for r in meta.get("related") or [] if isinstance(r, dict)]
    if related:
        out.append(Text("  related: " + "; ".join(related_line(r) for r in related), style="dim"))
    for e in meta.get("audit") or []:
        if isinstance(e, dict):
            bad = re.search(r"refus|denied|fail|error|timeout", str(e.get("outcome", "")), re.I)
            out.append(Text("  ⚙ " + audit_line(e), style="red" if bad else "#9aa5ce"))
    return out


def ago(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds}s" if seconds < 90 else f"{seconds // 60}m" if seconds < 5400 else f"{seconds // 3600}h"


def job_line(job: dict, now: float, index: int | None = None) -> Text:
    status = job.get("status", "?")
    stuck = status == "running" and now - (job.get("last_event") or job.get("created") or now) > STUCK_S
    dot, colour = {
        "running": ("◐", "yellow"),
        "done": ("●", "green"),
        "error": ("●", "red"),
        "interrupted": ("●", "red"),
        "cancelled": ("○", "yellow"),
    }.get(status, ("○", "dim"))
    t = Text()
    if index is not None:
        t.append(f"{index}. ", style="dim")
    t.append(dot + " ", style="red" if stuck else colour)
    t.append(f"{job.get('kind', '?'):<6} ", style="bold")
    t.append(f"{job.get('id', '')[:6]} ", style="dim")
    t.append((job.get("label") or "")[:28])
    end = job.get("ended") or now
    t.append(f"  {ago(end - (job.get('created') or end))}", style="dim")
    if stuck:
        t.append("  silent — stuck?", style="red")
    elif status in ("error", "interrupted"):
        t.append(f"  {(job.get('error') or status)[:40]}", style="red")
    return t


def diff_text(diff: str) -> Text:
    t = Text()
    for line in diff.splitlines():
        style = ("green" if line.startswith("+") and not line.startswith("+++")
                 else "red" if line.startswith("-") and not line.startswith("---")
                 else "cyan" if line.startswith("@@") else "")
        t.append(line + "\n", style=style)
    return t


class Title(Static):
    """The rainbow logo; the hue drifts slowly to the right."""

    def on_mount(self) -> None:
        self.phase = 0.0
        self.tick()
        self.set_interval(1 / 12, self.tick)

    def tick(self) -> None:
        self.phase = (self.phase + 0.006) % 1.0
        t = Text(justify="center")
        if self.size.width >= len(LOGO[0]) + 2 and self.app.size.height >= 30:
            for n, line in enumerate(LOGO):
                t.append_text(rainbow(line, self.phase + n * 0.03))
                t.append("\n")
        else:
            t.append_text(rainbow(SMALL_LOGO, self.phase, spread=0.08))
            t.append("\n")
        t.append_text(rainbow("repo-aware · memory-backed · local-first", self.phase + 0.5, spread=0.012, sat=0.45))
        self.update(t)


class ApprovalScreen(ModalScreen[bool]):
    """kgirl wants to edit a file or run a command: show what, and wait for y/n."""

    BINDINGS = [Binding("y", "answer(True)", "yes"), Binding("n", "answer(False)", "no"),
                Binding("escape", "answer(False)", "no")]
    DEFAULT_CSS = """
    ApprovalScreen { align: center middle; }
    #approval { width: 90%; max-width: 120; height: auto; max-height: 85%; border: thick $warning;
                background: $surface; padding: 1 2; }
    #approval-detail { height: auto; max-height: 30; border: round $primary 50%; margin: 1 0; }
    #approval-buttons { height: auto; align-horizontal: right; }
    #approval-buttons Button { margin-left: 2; }
    """

    def __init__(self, approval_id: str, question: str, detail: str):
        super().__init__()
        self.approval_id, self.question, self.detail = approval_id, question, detail

    def compose(self) -> ComposeResult:
        with Vertical(id="approval"):
            yield Static(Text(self.question, style="bold"), id="approval-question")
            with VerticalScroll(id="approval-detail"):
                yield Static(diff_text(self.detail) if self.detail else Text("(no detail)", style="dim"))
            with Horizontal(id="approval-buttons"):
                yield Button("No  [n]", id="no", variant="error")
                yield Button("Yes [y]", id="yes", variant="success")

    def on_button_pressed(self, ev: Button.Pressed) -> None:
        self.dismiss(ev.button.id == "yes")

    def action_answer(self, yes: bool) -> None:
        self.dismiss(yes)


class ComposeScreen(ModalScreen):
    """A multi-line editor for a long message or a /build spec: ctrl+s sends, ctrl+b builds, esc cancels.
    Dismisses with ("chat" | "build", text), or None."""

    BINDINGS = [Binding("ctrl+s", "done('chat')", "send"), Binding("ctrl+b", "done('build')", "build spec"),
                Binding("escape", "cancel", "cancel")]
    DEFAULT_CSS = """
    ComposeScreen { align: center middle; }
    #compose { width: 90%; max-width: 140; height: 80%; border: thick $accent; background: $surface; padding: 0 1; }
    #compose-text { height: 1fr; }
    #compose-hint { height: 1; color: $text-muted; }
    """

    def __init__(self, text: str = ""):
        super().__init__()
        self.initial = text

    def compose(self) -> ComposeResult:
        with Vertical(id="compose"):
            yield TextArea(self.initial, id="compose-text", soft_wrap=True, show_line_numbers=False)
            yield Static("ctrl+s send as a message · ctrl+b build it as a spec · esc cancel", id="compose-hint")

    def on_mount(self) -> None:
        self.query_one("#compose-text", TextArea).focus()

    def action_done(self, mode: str) -> None:
        text = self.query_one("#compose-text", TextArea).text
        self.dismiss((mode, text) if text.strip() else None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class HelpScreen(ModalScreen[None]):
    BINDINGS = [Binding("escape,q,question_mark,f1", "close", "close")]
    DEFAULT_CSS = """
    HelpScreen { align: center middle; }
    #help { width: auto; max-width: 110; height: auto; max-height: 90%; border: round $accent; background: $surface;
            padding: 1 2; }
    """

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="help"):
            yield Static(Text.from_markup(HELP + "\n\n[dim]esc closes[/]"))

    def action_close(self) -> None:
        self.dismiss(None)


def job_canonical_text(job: dict) -> str:
    """Complete unclipped text for a job record across all result shapes."""
    primary = job.get("primary_text")
    if isinstance(primary, str) and primary.strip():
        return primary
    result = job.get("result")
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        parts: list[str] = []
        for key in ("render", "text", "markdown", "explain", "code", "output", "stdout"):
            val = result.get(key)
            if isinstance(val, str) and val.strip():
                parts.append(val)
        for f in result.get("files") or []:
            if isinstance(f, dict) and f.get("diff"):
                parts.append(f.get("diff", ""))
        if parts:
            return "\n\n".join(parts)
        return json.dumps(result, indent=2, ensure_ascii=False, default=str)
    if result is not None:
        return str(result)
    return job.get("error") or ""


class JobDetailScreen(ModalScreen[None]):
    """Scrollable full job result modal: shows all result keys without clipping, with raw toggle & copy."""

    BINDINGS = [
        Binding("escape,q", "close", "close"),
        Binding("r", "toggle_raw", "raw/formatted"),
        Binding("y", "copy_result", "copy"),
    ]
    DEFAULT_CSS = """
    JobDetailScreen { align: center middle; }
    #job-detail-wrap { width: 94%; max-width: 150; height: 88%; border: thick $accent;
                       background: $surface; padding: 1 2; }
    #job-detail-head { height: auto; margin-bottom: 1; }
    #job-detail-log { height: 1fr; border: round $primary 40%; scrollbar-size-vertical: 1; }
    #job-detail-foot { height: 1; color: $text-muted; margin-top: 1; }
    """

    def __init__(self, job: dict, raw_text: str = ""):
        super().__init__()
        self.job = job
        self.raw_text = raw_text or job_canonical_text(job)
        self.raw_mode = False

    def compose(self) -> ComposeResult:
        with Vertical(id="job-detail-wrap"):
            yield Static(job_line(self.job, time.time()), id="job-detail-head")
            yield SelectableLog(id="job-detail-log", wrap=True, markup=False, highlight=False)
            yield Static("r toggle raw/structured · y copy full output · esc close", id="job-detail-foot")

    def on_mount(self) -> None:
        self.render_body()

    def render_body(self) -> None:
        log = self.query_one("#job-detail-log", SelectableLog)
        log.clear()
        j = self.job
        if j.get("error"):
            log.write(Text(f"error: {j['error']}", style="bold red"))
        if self.raw_mode:
            log.write(Text(self.raw_text or "(empty output)"))
            return
        result = j.get("result")
        if result is None:
            log.write(Text(self.raw_text or "(no result yet)", style="dim"))
        elif not isinstance(result, dict):
            log.write(Text(str(result)))
        else:
            shown_keys: set[str] = set()
            for key in ("render", "text", "markdown", "explain", "output", "stdout"):
                val = result.get(key)
                if isinstance(val, str) and val.strip():
                    shown_keys.add(key)
                    log.write(Text(f"── {key} ──", style="bold cyan"))
                    log.write(Text(val))
            if isinstance(result.get("files"), list) and result["files"]:
                shown_keys.add("files")
                log.write(Text(f"── files ({len(result['files'])}) ──", style="bold cyan"))
                for f in result["files"]:
                    if isinstance(f, dict):
                        log.write(Text(f.get("path", ""), style="bold"))
                        log.write(diff_text(f.get("diff", "")))
            if isinstance(result.get("code"), str) and result["code"].strip():
                shown_keys.add("code")
                log.write(Text("── code ──", style="bold cyan"))
                log.write(Text(result["code"], style="#9aa5ce"))
            if isinstance(result.get("citations"), list) and result["citations"]:
                shown_keys.add("citations")
                log.write(Text("── citations ──", style="bold cyan"))
                log.write(Text("\n".join(str(c) for c in result["citations"]), style="dim"))
            rest = {k: v for k, v in result.items() if k not in shown_keys}
            if rest:
                log.write(Text("── structured fields ──", style="bold cyan"))
                log.write(Text(json.dumps(rest, indent=2, ensure_ascii=False, default=str), style="dim"))
        evs = [e for e in (j.get("events") or []) if e.get("type") != "delta"]
        if evs:
            log.write(Text(f"── events ({len(evs)}) ──", style="bold cyan"))
            for e in evs[-50:]:
                log.write(Text(f"  #{e.get('seq', '-')} [{e.get('type', '')}] {e.get('text', '')}", style="dim"))
        log.scroll_home(animate=False)

    def action_toggle_raw(self) -> None:
        self.raw_mode = not self.raw_mode
        self.render_body()

    def action_copy_result(self) -> None:
        self.app.copy_noted(self.raw_text, f"job {self.job.get('id', '')[:6]}")

    def action_close(self) -> None:
        self.dismiss(None)


class KgirlUI(App):
    TITLE = "kgirl"
    CSS = """
    Screen { background: $background; }
    Title { height: auto; padding: 1 0 0 0; content-align: center middle; }
    #body { height: 1fr; }
    #left { width: 2fr; min-width: 40; border: round $primary 60%; border-title-color: $accent; padding: 0 1; }
    #right { width: 1fr; min-width: 30; }
    #chatlog { height: 1fr; scrollbar-size-vertical: 1; }
    #live { height: auto; max-height: 14; padding: 0 1; border-left: thick $accent 50%; display: none; }
    #prompt { dock: bottom; margin-top: 1; border: tall $accent 40%; }
    #prompt:focus { border: tall $accent; }
    #mode { height: 1; color: $text-muted; padding: 0 1; }
    #status { height: auto; border: round $secondary 60%; border-title-color: $secondary; padding: 0 1; }
    #jobs { height: auto; max-height: 9; border: round $warning 60%; border-title-color: $warning; padding: 0 1; }
    #searchbox { border: round $success 60%; border-title-color: $success; height: 1fr; padding: 0 1; }
    #q { margin-bottom: 1; }
    #hits { height: 1fr; scrollbar-size-vertical: 1; }
    KgirlUI.-narrow #body { layout: vertical; }
    KgirlUI.-narrow #left { width: 1fr; height: 2fr; min-width: 0; }
    KgirlUI.-narrow #right { width: 1fr; height: 1fr; min-width: 0; }
    KgirlUI.-narrow #status { display: none; }
    """
    BINDINGS = [
        Binding("ctrl+q", "quit", "quit"),
        Binding("ctrl+f", "focus_search", "search"),
        Binding("ctrl+l", "focus_chat", "chat"),
        Binding("ctrl+n", "new_chat", "new chat"),
        Binding("ctrl+r", "refresh_status", "refresh"),
        Binding("ctrl+o", "compose", "compose"),
        Binding("ctrl+y", "copy_any", "copy"),
        Binding("f1", "help", "help"),
        Binding("question_mark", "help", "help", show=False),
    ]
    STATUS_EVERY = 30.0
    CODE_EVERY = 60.0

    def __init__(self, backend, new: bool = False, conv: int | None = None, pump_interval: float = 0.05):
        super().__init__()
        self.backend = backend
        self.inbox: queue.Queue = backend.events()
        self.pump_interval = pump_interval
        self.new_next = new
        self.start_conv = conv
        self.conv: int | None = None
        self.chat_job: str | None = None
        self.chat_started = 0.0
        self._buf = ""
        self.markdown = True
        self.show_events = False
        self.code_changed: dict | None = None
        self.approvals: list[dict] = []         # waiting to be shown, oldest first
        self.approval_open: str | None = None
        self.last_answer = ""                   # raw text of kgirl's newest answer, for ctrl+y and /copy
        self.last_job_id: str | None = None
        self._quit_confirm_at = 0.0

    # ---------------------------------------------------------------- layout
    def compose(self) -> ComposeResult:
        yield Title()
        with Horizontal(id="body"):
            with Vertical(id="left"):
                yield SelectableLog(id="chatlog", wrap=True, markup=False, highlight=False)
                yield Static(id="live")
                yield KInput(placeholder="talk to kgirl…  (/help for commands · paste any length)", id="prompt",
                             long_paste=True)
                yield Static(id="mode")
            with Vertical(id="right"):
                yield Static(id="status")
                yield Static(id="jobs")
                with Vertical(id="searchbox"):
                    yield KInput(placeholder="search code…", id="q")
                    yield SelectableLog(id="hits", wrap=True, markup=False, auto_scroll=False)
        yield Footer()

    WIDGETS = ("left", "chatlog", "live", "prompt", "mode", "status", "jobs", "searchbox", "q", "hits")

    def w(self, name: str):
        """A widget of the main screen. Cached at mount: `query_one` searches the ACTIVE screen, so a timer
        firing while a modal is open (or during shutdown) would not find the panes."""
        return self._widgets[name]

    def on_mount(self) -> None:
        self._widgets = {name: self.query_one(f"#{name}") for name in self.WIDGETS}
        self.theme = "tokyo-night"
        self.w("left").border_title = "chat"
        self.w("status").border_title = "status"
        self.w("jobs").border_title = "jobs"
        self.w("searchbox").border_title = "code search"
        self.set_class(self.size.width < NARROW, "-narrow")
        self.open_conversation(self.first_conversation())
        self.render_jobs()
        self.set_interval(self.pump_interval, self.pump)
        self.set_interval(1.0, self.render_jobs)
        self.action_refresh_status()
        self.set_interval(self.STATUS_EVERY, self.action_refresh_status)
        self.check_code()
        self.set_interval(self.CODE_EVERY, self.check_code)
        self.w("prompt").focus()

    def on_resize(self, event: events.Resize) -> None:
        self.set_class(event.size.width < NARROW, "-narrow")

    @property
    def log_(self) -> RichLog:
        return self.w("chatlog")

    def say(self, text: str | Text, style: str = "") -> None:
        self.log_.write(text if isinstance(text, Text) else Text(text, style=style))

    def first_conversation(self) -> int:
        if self.start_conv is not None and self.backend.exists(self.start_conv):
            return self.start_conv
        if self.start_conv is not None:
            self.say(f"no conversation #{self.start_conv}; resuming the latest", "red")
        conv = self.backend.conversation(new=self.new_next)
        self.new_next = False
        return conv

    def open_conversation(self, conv: int) -> None:
        self.conv = conv
        title = self.backend.title(conv)
        self.w("left").border_title = f"chat · #{conv}" + (f" · {title}" if title else "")
        history = self.backend.history(conv)
        if history:
            self.say(f"── conversation #{conv}, last {len(history)} messages ──", "dim")
            for turn in history:
                self.show_turn(turn)
        else:
            self.say(f"── conversation #{conv} (new) · type a message, or /help ──", "dim")
        self.show_mode()

    def write_markdown_or_raw(self, text: str) -> None:
        """Render Markdown durably, falling back to exact raw text if Markdown rendering raises."""
        if not self.markdown:
            self.log_.write(Text(text))
            return
        try:
            self.log_.write(Markdown(text, code_theme="monokai"))
        except Exception as exc:  # noqa: BLE001 - never lose an answer to a renderer error
            self.log_.write(Text(text))
            self.say(f"  [raw fallback: markdown render failed: {type(exc).__name__}]", "dim")

    def show_turn(self, turn: dict) -> None:
        if turn["role"] == "user":
            self.say(Text.assemble(("\nyou ", "bold cyan"), ("› ", "dim"), turn["text"]))
            return
        self.say(Text.assemble(("kgirl ", "bold magenta"), ("› ", "dim")))
        self.last_answer = turn["text"]
        self.write_markdown_or_raw(turn["text"])
        chips = rules_chips(turn)
        if chips is not None:
            self.say(chips)
        for line in meta_lines(turn):
            self.say(line)

    def show_mode(self) -> None:
        ws = self.backend.workspace()
        parts = [f"#{self.conv}"]
        if self.chat_job:
            parts.insert(0, "[magenta]thinking…[/]")
        parts.append(f"[yellow]{escape(ws['root'])}[/] · " + ("[red]edits auto[/]" if ws["auto_edit"] else "asks before edits")
                     if ws else "no project dir")
        parts.append("events shown" if self.show_events else "events hidden")
        if self.code_changed:
            parts.append("[b yellow]code changed · restart kgirl ui[/]")
        self.w("mode").update(Text.from_markup(" · ".join(parts)))

    # ---------------------------------------------------------------- actions
    def action_focus_search(self) -> None:
        self.w("q").focus()

    def action_focus_chat(self) -> None:
        self.w("prompt").focus()

    def action_new_chat(self, title: str = "") -> None:
        if self.chat_job:
            self.say("kgirl is still answering; start a new conversation when it is done", "yellow")
            return
        self.log_.clear()
        self.open_conversation(self.backend.conversation(new=True, title=title))

    def action_compose(self, text: str = "") -> None:
        if isinstance(self.screen, ModalScreen):
            return

        def done(result) -> None:
            if not result:
                return
            mode, body = result
            if mode == "build":
                self.start_job("build", body)
            else:
                self.converse(body.strip())

        self.push_screen(ComposeScreen(text), done)

    @on(KInput.LongPaste)        # only #prompt has long_paste on
    def long_paste(self, ev: KInput.LongPaste) -> None:
        self.action_compose(ev.text)

    # ---------------------------------------------------------------- copy
    def copy_to_clipboard(self, text: str) -> None:
        """Textual's OSC 52 copy, plus the desktop clipboard tool, so a copy works in terminals that ignore
        OSC 52. Every copy (ctrl+c, ctrl+y, /copy, a mouse selection) comes through here."""
        if not text:
            return
        super().copy_to_clipboard(text)
        system_copy(text)

    def copy_noted(self, text: str, what: str) -> None:
        self.copy_to_clipboard(text)
        self.notify(f"copied {what} ({len(text):,} chars)", timeout=2)

    def action_copy_any(self) -> None:
        """ctrl+y: mouse selection, else open JobDetailScreen output, else latest answer."""
        selected = self.screen.get_selected_text()
        if selected:
            self.copy_noted(selected, "selection")
        elif isinstance(self.screen, JobDetailScreen) and self.screen.raw_text:
            self.copy_noted(self.screen.raw_text, f"job {self.screen.job.get('id', '')[:6]}")
        elif self.last_answer:
            self.copy_noted(self.last_answer, "last answer")
        else:
            self.notify("nothing to copy yet", severity="warning", timeout=2)

    async def action_quit(self) -> None:
        """Confirm ctrl+q when a job is currently running so work isn't killed by mistake."""
        running = [j for j in self.backend.jobs() if j.get("status") == "running"]
        now = time.monotonic()
        if running and now - self._quit_confirm_at > 5.0:
            self._quit_confirm_at = now
            self.notify(f"{len(running)} job(s) running — press ctrl+q again within 5s to quit",
                        severity="warning", timeout=5)
            return
        self.exit()

    def on_mouse_up(self, event: events.MouseUp) -> None:
        """A finished drag-selection is copied at once, like a terminal selection."""
        def grab() -> None:
            selected = self.screen.get_selected_text()
            if selected and selected != getattr(self, "_last_auto_copy", None):
                self._last_auto_copy = selected
                self.copy_noted(selected, "selection")
        self.call_after_refresh(grab)

    def action_help(self) -> None:
        if not isinstance(self.screen, ModalScreen):
            self.push_screen(HelpScreen())

    @work(exclusive=True, group="status", thread=True)
    def action_refresh_status(self) -> None:
        try:
            st = self.backend.status()
        except Exception as exc:  # noqa: BLE001 - a status probe failing is shown, never fatal
            st = {"error": f"{type(exc).__name__}: {exc}"}
        self.call_from_thread(self.render_status, st)

    def render_status(self, st: dict) -> None:
        t = Text()

        def row(label: str, value: str, ok: bool | None) -> None:
            t.append("● ", style={True: "green", False: "red", None: "yellow"}[ok])
            t.append(f"{label:<7}", style="bold")
            t.append(value + "\n")

        if st.get("error"):
            row("status", st["error"][:60], False)
        route = st.get("route") or {}
        for role in ("chat", "build"):
            if role in route:
                row(role, route[role] or "no backend", bool(route[role]))
        gpu = st.get("gpu")
        if gpu:
            temp = gpu.get("temperature", 0)
            row("gpu", f"{temp:.0f}°C · {gpu.get('memory_used', 0) / 1024:.1f}/{gpu.get('memory_total', 0) / 1024:.1f} GB",
                None if 80 <= temp < 95 else temp < 80)
        sl = st.get("slots")
        if sl:
            win = f" · window {st['window']:,}" if st.get("window") else ""
            row("slots", f"{sl['busy']}/{sl['size']} busy{win}", True if sl["busy"] < sl["size"] else None)
        ollama = st.get("ollama") or {}
        if ollama.get("error"):
            row("models", "Ollama unreachable", False)
        elif "models" in ollama:
            names = [f"{m['name']}" + ("" if m.get("gpu_pct", 100) >= 100 else f" ({m['gpu_pct']:.0f}% GPU)")
                     for m in ollama["models"]]
            row("models", ", ".join(names) or "none loaded", True if names else None)
        if "retriever" in st:
            row("chunks", "indexed" if st["retriever"] else "no chunk index (symbols only)", st["retriever"] or None)
        for w in st.get("warnings") or []:
            t.append(f"  ! {w}\n", style="red")
        t.append(time.strftime("updated %H:%M:%S"), style="dim")
        self.w("status").update(t)

    def render_jobs(self) -> None:
        jobs = self.backend.jobs()
        now = time.time()
        t = Text()
        for idx, job in enumerate(jobs[:6], 1):
            t.append_text(job_line(job, now, index=idx))
            t.append("\n")
        if not jobs:
            t.append("no jobs yet · /task /build /helix /run", style="dim")
        elif len(jobs) > 6:
            t.append(f"+{len(jobs) - 6} more · /jobs · /job 1 open", style="dim")
        t.rstrip()
        self.w("jobs").update(t)

    @work(exclusive=True, group="code", thread=True)
    def check_code(self) -> None:
        try:
            st = self.backend.code()
        except Exception:  # noqa: BLE001 - the hint is advisory
            return
        if st.get("changed"):
            self.call_from_thread(self.code_drifted, st)

    def code_drifted(self, st: dict) -> None:
        first = self.code_changed is None
        self.code_changed = st
        if first:
            self.say(f"the code under {st.get('root')} changed since kgirl ui started "
                     f"({st.get('startup')} → {st.get('current')}); restart kgirl ui to run it", "bold yellow")
        self.show_mode()

    # ---------------------------------------------------------------- the event pump
    def pump(self) -> None:
        for _ in range(500):
            try:
                ev = self.inbox.get_nowait()
            except queue.Empty:
                return
            try:
                self.handle_event(ev)
            except Exception as exc:  # noqa: BLE001 - one bad event must not stop the pump
                self.say(f"(ui event error: {type(exc).__name__}: {exc})", "red")

    def handle_event(self, ev: dict) -> None:
        kind = ev.get("type")
        if kind == "job":
            e = ev.get("event") or {}
            if ev.get("job") == self.chat_job:
                if e.get("type") == "delta":
                    self.stream(e.get("text", ""))
                elif e.get("type") == "queued" or (self.show_events and e.get("type") == "status"):
                    self.say(f"  · {e.get('text', '')}", "dim")
        elif kind == "job_start":
            self.render_jobs()
        elif kind == "job_end":
            self.render_jobs()
            if ev.get("job") == self.chat_job:
                self.finish_chat(ev)
            else:
                self.job_ended(ev)
        elif kind == "approval":
            self.approvals.append(ev)
            self.next_approval()
        elif kind == "approval_done":
            self.approvals = [a for a in self.approvals if a.get("id") != ev.get("id")]
            if self.approval_open == ev.get("id") and isinstance(self.screen, ApprovalScreen):
                self.approval_open = None
                self.screen.dismiss(None)      # answered elsewhere or timed out: nothing to send
        elif kind == "workspace":
            self.say(f"  · {ev.get('text', '')}", "yellow")
        elif kind == "daemon" and self.show_events:
            d = ev.get("event") or {}
            if d.get("topic") == "daemon.mcp.call":
                p = d.get("payload") or {}
                self.say(f"  · [daemon · {p.get('caller', 'mcp')}] {p.get('tool', '')}", "dim")

    # ---------------------------------------------------------------- approvals
    def next_approval(self) -> None:
        if self.approval_open is not None or not self.approvals:
            return
        ap = self.approvals.pop(0)
        self.approval_open = ap["id"]

        def answered(yes: bool | None) -> None:
            if yes is not None and self.approval_open == ap["id"]:
                ok = self.backend.approve(ap["id"], yes)
                self.say(f"  · {'approved' if yes else 'declined'}: {ap.get('question', '')}"
                         + ("" if ok else " (too late: it had already timed out)"), "green" if yes else "yellow")
            self.approval_open = None
            self.next_approval()

        self.push_screen(ApprovalScreen(ap["id"], ap.get("question", ""), ap.get("detail", "")), answered)

    # ---------------------------------------------------------------- chat
    def converse(self, msg: str) -> None:
        if self.chat_job:
            self.say("kgirl is still answering; wait for it, or watch the job tray", "yellow")
            return
        self.say(Text.assemble(("\nyou ", "bold cyan"), ("› ", "dim"), msg))
        try:
            self.chat_job = self.backend.chat(self.conv, msg)
        except Exception as exc:  # noqa: BLE001
            self.say(f"could not start the chat: {exc}", "red")
            return
        self.chat_started = time.monotonic()
        self._buf = ""
        self.show_mode()

    def stream(self, text: str) -> None:
        """The answer as it arrives, in the live pane under the log. The log gets the final answer once it ends
        (rendered as Markdown, and after any rules-check revision), so the stream itself stays plain."""
        self._buf += text
        live = self.w("live")
        live.display = True
        tail = "\n".join(self._buf.split("\n")[-LIVE_LINES:])[-LIVE_LINES * 160:]   # the newest text stays in view
        live.update(Text.assemble(("kgirl › ", "bold magenta"), tail))

    def end_stream(self) -> str:
        live = self.w("live")
        live.update("")
        live.display = False
        text, self._buf = self._buf, ""
        return text

    def finish_chat(self, ev: dict) -> None:
        streamed = self.end_stream()
        jid = ev.get("job")
        self.last_job_id = jid
        job = self.backend.job(jid) or {}
        result = job.get("result") or {}
        final_text = (result.get("text") if isinstance(result, dict) else "") or job.get("primary_text") or streamed
        if ev.get("status") == "error":
            if streamed.strip():
                self.say(Text(streamed, style="dim"))
            self.say(f"chat failed: {ev.get('error') or job.get('error')}", "red")
        elif final_text and final_text.strip():
            self.show_turn({**(result if isinstance(result, dict) else {}), "role": "assistant", "text": final_text})
        took = time.monotonic() - self.chat_started
        extra = [f"recalled {len(result['recalled'])}"] if isinstance(result, dict) and result.get("recalled") else []
        extra += [f"remembered {', '.join(result['stored'])}"] if isinstance(result, dict) and result.get("stored") else []
        if jid:
            extra.append(f"/job {jid[:6]} open")
        self.say("  " + " · ".join([f"chat · {took:.1f}s", *extra]), "dim")
        self.chat_job = None
        self.show_mode()

    def job_ended(self, ev: dict) -> None:
        jid, kind, status = ev.get("job", ""), ev.get("kind", "job"), ev.get("status")
        self.last_job_id = jid
        if status in ("error", "interrupted", "cancelled"):
            self.say(f"  ✗ {kind} {jid[:6]} {status}: {ev.get('error', '')}", "red")
            return
        job = self.backend.job(jid) or {}
        result = job.get("result") or {}
        if kind == "ask":
            self.show_ask(result)
            return
        hint = f"/job {jid[:6]} to see it · /job {jid[:6]} open for modal"
        if kind == "task" and result.get("files"):
            hint = f"{len(result['files'])} file(s) verified · /job {jid[:6]} for the diff · /apply writes it"
        elif kind == "write" and result.get("draft") is not None:
            hint = f"saved as draft #{result['draft']} · /job {jid[:6]} to read it · /resume {result['draft']} continues it"
        elif kind in ("build", "builder") and "confidence" in result:
            hint = f"confidence {result['confidence']:.2f} · /job {jid[:6]} for the code"
        elif kind == "subsystem" and isinstance(result, dict):
            sub_ok = "ok" if result.get("ok") else "check output"
            hint = f"{result.get('subsystem', '')}:{result.get('action', '')} ({sub_ok}) · /job {jid[:6]} open"
        self.say(f"  ✓ {kind} {jid[:6]} done · {hint}", "green")

    def ask(self, question: str) -> None:
        if not question:
            self.say("/ask QUESTION", "red")
            return
        self.say(Text.assemble(("\nyou ", "bold cyan"), ("ask › ", "dim"), question))
        self.backend.ask(question)
        self.render_jobs()

    def show_ask(self, result: dict) -> None:
        """A finished /ask: the answer like a chat answer, then where it came from. It stays out of the conversation."""
        self.say(Text.assemble(("kgirl ", "bold magenta"), ("ask › ", "dim")))
        text = result.get("text") or "(no answer)"
        self.last_answer = text
        self.write_markdown_or_raw(text)
        foot = [f"ask · {result.get('intent', '?')} via {result.get('backend', '?')}"]
        if result.get("context_tokens"):
            foot.append(f"~{result['context_tokens']} ctx tokens")
        self.say("  " + " · ".join(foot), "dim")
        cites = result.get("citations") or []
        if cites:
            self.say("  " + ", ".join(cites[:10]), "dim")

    # ---------------------------------------------------------------- input
    @on(Input.Submitted, "#prompt")
    def chat_submitted(self, ev: Input.Submitted) -> None:
        msg = ev.value.strip()
        ev.input.value = ""
        if not msg:
            return
        if msg.startswith("/"):
            cmd, _, arg = msg[1:].partition(" ")
            try:
                self.slash(cmd.lower(), arg.strip())
            except Exception as exc:  # noqa: BLE001 - keep the session alive
                self.say(f"(/{cmd}: {type(exc).__name__}: {exc})", "red")
            return
        self.converse(msg)

    @on(Input.Submitted, "#q")
    def search_submitted(self, ev: Input.Submitted) -> None:
        self.code_search(ev.value)

    @work(thread=True, exclusive=True, group="apply")
    def apply_in_background(self, conv: int) -> None:
        """/apply off the UI thread. Applying an edit writes through the workspace, which asks for approval; the
        approval reaches the screen through `pump` on this app's own loop, so calling apply on that loop waited
        for a dialog that could never open (until the approval timed out)."""
        try:
            out = self.backend.apply(conv)
        except Exception as exc:  # noqa: BLE001 - keep the session alive
            out = f"(/apply: {type(exc).__name__}: {exc})"
        self.call_from_thread(self.say, out)

    def slash(self, cmd: str, arg: str) -> None:
        b = self.backend
        if cmd in ("quit", "exit", "q"):
            self.exit()
        elif cmd == "help":
            self.say(Text.from_markup(HELP))
        elif cmd == "clear":
            self.log_.clear()
        elif cmd == "paste":
            self.action_compose(arg)
        elif cmd == "copy":
            if arg == "all":
                self.copy_noted("\n".join(s.text.rstrip() for s in self.log_.lines).strip(), "chat pane")
            elif self.last_answer:
                self.copy_noted(self.last_answer, "last answer")
            else:
                self.say("no answer to copy yet", "dim")
        elif cmd == "new":
            self.action_new_chat(arg)
        elif cmd == "list":
            for c in b.conversations():
                self.say(f"#{c['id']:<5} {(c['title'] or '(untitled)')[:36]:<36} {(c['summary'] or '')[:70]}")
        elif cmd == "open":
            if not arg.isdigit() or not b.exists(int(arg)):
                self.say(f"no conversation {arg or '(give an id)'}; /list shows them", "red")
            elif self.chat_job:
                self.say("kgirl is still answering; switch when it is done", "yellow")
            else:
                self.log_.clear()
                self.open_conversation(int(arg))
        elif cmd == "find":
            hits = b.find(arg) if arg else []
            for h in hits:
                self.say(f"#{h['conv_id']:<5} {h['role']:<9} {' '.join(h['text'].split())[:100]}")
            if not hits:
                self.say("no matching messages" if arg else "/find words", "dim")
        elif cmd == "recap":
            self.say(b.recap(self.conv))
        elif cmd in ("good", "bad"):
            self.say(b.feedback(self.conv, "positive" if cmd == "good" else "negative"), "dim")
        elif cmd == "rules":
            r = b.rules()
            if not r.get("available"):
                self.say("the rules check is not part of this build", "dim")
            for rule in r.get("rules", []):
                self.say(f"#{rule['id']:<5} {rule['text']}" + (f"  [{rule['scope']}]" if rule.get("scope") not in (None, "*") else ""))
            if r.get("available") and not r.get("rules"):
                self.say('no standing rules yet · tell kgirl "never …" or "always …" to add one', "dim")
        elif cmd == "context":
            ctx = b.context(self.conv)
            if ctx.get("report"):
                self.say(ctx["report"])
            elif ctx.get("budget"):
                self.say(budget_line(ctx["budget"]))
            else:
                self.say("no prompt budget recorded for this conversation" if ctx.get("available")
                         else "this build does not record the prompt budget", "dim")
        elif cmd == "write":
            if not arg:
                self.say("/write BRIEF  (or ctrl+o for a long brief)", "red")
            else:
                self.say(f"  ◐ write {b.write(self.conv, arg)[:6]} started · it shows in the job tray", "dim")
                self.render_jobs()
        elif cmd == "drafts":
            d = b.drafts()
            if not d.get("available"):
                self.say("this build keeps no drafts", "dim")
            for x in d.get("drafts", []):
                self.say(f"#{x['id']:<5} {(x['title'] or '(untitled)')[:40]:<40} {x['progress']}  (conv #{x['conv_id']})")
            if d.get("available") and not d.get("drafts"):
                self.say("no drafts yet · /write BRIEF", "dim")
        elif cmd == "resume":
            if not arg.isdigit():
                self.say("/resume DRAFT_ID  (/drafts lists them)", "red")
            else:
                self.say(f"  ◐ write {b.resume_draft(int(arg))[:6]} resumes draft #{arg}", "dim")
                self.render_jobs()
        elif cmd == "doctor":
            self.say("  · checking health (read-only)…", "dim")
            self.run_doctor()
        elif cmd == "verify":
            if arg:
                verify = b.set_verify(arg)
                self.say(f"verifier: {verify}")
            else:
                self.say("/verify CMD sets the command that proves a task's change, e.g. /verify python3 -m pytest -q", "dim")
        elif cmd == "allow":
            self.say(b.allow(arg) if arg else "/allow CMD lets kgirl run CMD here without asking")
        elif cmd == "md":
            if arg not in ("on", "off"):
                self.say(f"/md on|off  (answers render as Markdown: {'on' if self.markdown else 'off'})", "dim")
            else:
                self.markdown = arg == "on"
                self.say(f"Markdown rendering {arg}", "dim")
        elif cmd == "diff":
            d = b.diff()
            self.say(diff_text(d) if d.startswith(("---", "diff", "@@")) else Text(d))
        elif cmd == "undo":
            self.say(b.undo())
        elif cmd == "auto":
            if arg not in ("on", "off"):
                self.say("/auto on|off", "red")
            else:
                self.say(b.set_auto(arg == "on"))
                self.show_mode()
        elif cmd == "apply":
            self.say("applying… if kgirl asks to write a file, answer in the dialog", "dim")
            self.apply_in_background(self.conv)
        elif cmd == "ws":
            ws = b.workspace()
            if ws is None:
                self.say("no project directory attached; start kgirl ui inside one, or pass --dir", "dim")
            else:
                self.say(f"project: {ws['root']}\nedits: {'apply without asking' if ws['auto_edit'] else 'ask first'}\n"
                         f"allowed commands: {', '.join(ws['allowed']) or 'none (kgirl asks)'}")
        elif cmd in ("task", "build", "helix"):
            self.start_job(cmd, arg)
        elif cmd == "ask":
            self.ask(arg)
        elif cmd == "jobs":
            jobs, now = b.jobs(), time.time()
            for idx, job in enumerate(jobs, 1):
                self.say(job_line(job, now, index=idx))
            if not jobs:
                self.say("no jobs yet", "dim")
        elif cmd == "job":
            self.show_job(arg)
        elif cmd in ("caps", "info", "capabilities"):
            self.say("  · collecting live capability context…", "dim")
            self.run_caps()
        elif cmd == "repo":
            self.show_repo_map(arg)
        elif cmd == "run":
            self.run_subsystem_cmd(arg)
        elif cmd == "efl":
            self.run_subsystem_cmd(f"efl {arg or 'verify'}")
        elif cmd == "nexus":
            self.run_subsystem_cmd(f"nexus {arg or 'status'}")
        elif cmd == "tools":
            self.show_bundled_tools()
        elif cmd == "explain":
            self.explain_build()
        elif cmd == "events":
            self.show_events = not self.show_events
            self.show_mode()
        elif cmd == "code":
            self.show_code()
        elif cmd in ("s", "search"):
            self.w("q").value = arg
            self.code_search(arg)
        elif cmd == "app":
            fn = getattr(b, "open_app", None)
            self.say(fn(arg) if (callable(fn) and arg) else ("/app NAME (e.g. /app spotify)" if callable(fn) else "desktop tools unavailable"))
        elif cmd == "media":
            fn = getattr(b, "media", None)
            self.say(fn(arg or "status") if callable(fn) else "desktop tools unavailable")
        elif cmd == "vol":
            fn = getattr(b, "volume", None)
            self.say(fn(arg) if callable(fn) else "desktop tools unavailable")
        elif cmd == "sh":
            fn = getattr(b, "host_run", None)
            self.say(fn(arg) if (callable(fn) and arg) else ("/sh COMMAND" if callable(fn) else "desktop tools unavailable"))
        elif cmd == "exec":
            fn = getattr(b, "set_full_exec", None)
            val = arg.strip().lower()
            if not callable(fn):
                self.say("execution toggle unavailable", "red")
            elif not val or val == "status":
                cur = bool(getattr(b, "full_exec", lambda: False)())
                self.say(f"execution mode: {'full user-exec' if cur else 'guarded'} (/exec full | /exec guarded)")
            elif val in ("full", "on", "user", "true"):
                self.say(fn(True))
                self.show_mode()
            elif val in ("guarded", "off", "safe", "false"):
                self.say(fn(False))
                self.show_mode()
            else:
                self.say("/exec full|guarded|status", "red")
        elif cmd == "cd":
            fn = getattr(b, "attach_workspace", None)
            if callable(fn) and arg:
                self.say(fn(arg))
                self.show_mode()
            else:
                self.say("/cd PATH  (attach or switch active project directory)", "dim")
        elif cmd == "git":
            fn = getattr(b, "git_cmd", None)
            if not callable(fn):
                self.say("git tool unavailable", "red")
            else:
                parts = shlex.split(arg) if arg.strip() else ["status"]
                self.say(fn(parts[0], args=" ".join(parts[1:])))
        elif cmd == "sessions":
            fn = getattr(b, "sessions_cmd", None)
            if not callable(fn):
                self.say("sessions tool unavailable", "red")
            else:
                parts = shlex.split(arg) if arg.strip() else ["list"]
                act = parts[0].lower()
                if act in ("msg", "message", "send") and len(parts) >= 3:
                    self.say(fn("message", to=parts[1], message=" ".join(parts[2:])))
                elif act == "note" and len(parts) >= 2:
                    self.say(fn("note", message=" ".join(parts[1:])))
                else:
                    self.say(fn(act, project=parts[1] if len(parts) > 1 else None))
        elif cmd in ("model", "models", "weights", "quant", "situation"):
            fn = getattr(b, "models_cmd", None)
            if not callable(fn):
                self.say("model/weight router unavailable", "red")
            else:
                from ..cli_mind import parse_model_slash
                self.say(fn(parse_model_slash(cmd, arg)))
                self.refresh_status()
        else:
            self.say(f"unknown command /{cmd} — /help", "red")

    def start_job(self, kind: str, arg: str) -> None:
        if not arg:
            self.say({"task": "/task GOAL", "build": "/build SPEC  or  /build @spec.md",
                      "helix": "/helix TASK"}[kind], "red")
            return
        if kind == "build" and arg.startswith("@"):
            path = Path(arg[1:]).expanduser()
            try:
                arg = path.read_text(encoding="utf-8")
            except OSError as exc:
                self.say(f"cannot read {path}: {exc.strerror or exc}", "red")
                return
        if kind == "task":
            jid = self.backend.task(self.conv, arg)
        elif kind == "build":
            jid = self.backend.build(arg)
        else:
            jid = self.backend.helix(arg)
        self.say(f"  ◐ {kind} {jid[:6]} started · it shows in the job tray", "dim")
        self.render_jobs()

    def _resolve_job_id(self, selector: str) -> str | None:
        jobs = self.backend.jobs()
        if not selector:
            return jobs[0]["id"] if jobs else None
        if selector.isdigit():
            idx = int(selector)
            if 1 <= idx <= len(jobs):
                return jobs[idx - 1]["id"]
        matches = [j for j in jobs if j["id"].startswith(selector)]
        if len(matches) == 1:
            return matches[0]["id"]
        if len(matches) > 1:
            self.say(f"{len(matches)} jobs start with {selector}", "red")
            return None
        self.say("no such job; /jobs lists them (use a number or id prefix)", "red")
        return None

    def show_job(self, arg: str) -> None:
        parts = arg.split(None, 2)
        if not parts:
            jobs = self.backend.jobs()
            if not jobs:
                self.say("no jobs yet", "dim")
                return
            now = time.time()
            self.say("── recent jobs (/job N open | raw | copy | save PATH) ──", "dim")
            for idx, j in enumerate(jobs[:12], 1):
                self.say(job_line(j, now, index=idx))
            newest = self.backend.job(jobs[0]["id"])
            if newest is not None and not isinstance(self.screen, ModalScreen):
                raw_fn = getattr(self.backend, "job_output", None)
                raw = raw_fn(jobs[0]["id"]) if callable(raw_fn) else ""
                self.push_screen(JobDetailScreen(newest, raw_text=raw or ""))
            return

        selector = parts[0]
        subcmd = parts[1].lower() if len(parts) > 1 else ""
        extra = parts[2].strip() if len(parts) > 2 else ""

        jid = self._resolve_job_id(selector)
        if not jid:
            return
        if subcmd == "cancel":
            cancel_fn = getattr(self.backend, "cancel_job", None)
            ok = cancel_fn(jid) if callable(cancel_fn) else False
            self.say(f"cancellation requested for {jid[:6]}" if ok else f"job {jid[:6]} is not running",
                     "yellow" if ok else "dim")
            return

        job = self.backend.job(jid) or {}
        raw_fn = getattr(self.backend, "job_output", None)
        canonical = (raw_fn(jid) if callable(raw_fn) else None) or job_canonical_text(job)

        if subcmd in ("open", "modal"):
            if not isinstance(self.screen, ModalScreen):
                self.push_screen(JobDetailScreen(job, raw_text=canonical))
            return
        if subcmd == "raw":
            self.say(job_line(job, time.time()))
            self.say(canonical or "(empty output)")
            return
        if subcmd == "copy":
            self.copy_noted(canonical, f"job {jid[:6]}")
            return
        if subcmd == "save":
            if not extra:
                self.say("/job ID save RELATIVE_PATH", "red")
                return
            ws = self.backend.workspace()
            if not ws or not ws.get("root"):
                self.say("cannot save without an attached workspace (start kgirl ui inside one)", "red")
                return
            root = Path(ws["root"]).resolve()
            dest = (root / extra).resolve()
            if not dest.is_relative_to(root):
                self.say("refused: save path must stay inside the attached workspace", "red")
                return
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(canonical, encoding="utf-8")
            self.say(f"saved {len(canonical):,} chars to {dest}", "green")
            return

        self.say(job_line(job, time.time()))
        if job.get("error"):
            self.say(job["error"], "red")
        result = job.get("result")
        if result is None:
            if canonical:
                self.say(canonical)
        elif not isinstance(result, dict):
            self.say(str(result))
        else:
            shown: set[str] = set()
            for key in ("render", "text", "markdown", "explain", "output", "stdout"):
                if isinstance(result.get(key), str) and result[key].strip():
                    shown.add(key)
                    self.say(result[key])
            for f in result.get("files") or []:
                shown.add("files")
                self.say(diff_text(f.get("diff", "")))
            if isinstance(result.get("code"), str) and result["code"].strip():
                shown.add("code")
                self.say(Text(result["code"], style="#9aa5ce"))
            if isinstance(result.get("citations"), list) and result["citations"]:
                shown.add("citations")
                self.say("  citations: " + ", ".join(str(c) for c in result["citations"]), "dim")
            rest = {k: v for k, v in result.items() if k not in shown and k not in ("conv_id", "tools", "audit")}
            if not shown and rest:
                self.say(json.dumps(rest, indent=2, ensure_ascii=False, default=str))
        if job.get("status") == "running":
            last = [e.get("text", "") for e in job.get("events") or [] if e.get("type") in ("status", "queued")]
            self.say(f"  running · {last[-1] if last else 'no progress yet'}", "dim")

    @work(exclusive=True, group="caps", thread=True)
    def run_caps(self) -> None:
        fn = getattr(self.backend, "capabilities", None)
        if not callable(fn):
            self.call_from_thread(self.say, "capability context unavailable on this backend", "dim")
            return
        try:
            d = fn()
        except Exception as exc:  # noqa: BLE001
            self.call_from_thread(self.say, f"capabilities failed: {type(exc).__name__}: {exc}", "red")
            return
        self.call_from_thread(self.show_caps, d)

    def show_caps(self, d: dict) -> None:
        self.say("── UI v2 Capability & Freedom Context ──", "bold cyan")
        ws = d.get("workspace") or {}
        self.say(f"  workspace: {ws.get('root') or 'none'} · auto_edit={ws.get('auto_edit', False)}")
        perms = d.get("permissions") or {}
        for label, key, style in (
            ("can read", "can_read", "green"),
            ("can write", "can_write", "cyan"),
            ("can run", "can_run", "cyan"),
            ("reversible", "reversible", "green"),
            ("never automatic", "not_automatic", "yellow"),
        ):
            self.say(f"  [{label}]", style)
            for item in perms.get(key) or []:
                self.say(f"    • {item}", "dim")
        routes = d.get("routes") or {}
        if routes:
            rline = ", ".join(f"{r}={v.get('active') or 'off'}" for r, v in routes.items())
            self.say(f"  routes: {rline}")
        deps = d.get("dependencies") or []
        avail = [x["name"] for x in deps if x.get("available")]
        unavail = [x["name"] for x in deps if not x.get("available")]
        self.say(f"  available ({len(avail)}): {', '.join(avail)}", "green")
        if unavail:
            self.say(f"  unavailable ({len(unavail)}): {', '.join(unavail)}", "yellow")

    def show_repo_map(self, query: str) -> None:
        fn = getattr(self.backend, "repo_map", None)
        if not callable(fn):
            self.say("repo map unavailable on this backend", "dim")
            return
        d = fn(query=query)
        self.say(f"── Whole-Repo Integration Map ({d.get('total', 0)} matches) ──", "bold cyan")
        for item in d.get("items") or []:
            acts = " · ".join(f"/run {item['id']} {a['id']}" for a in (item.get("actions") or []))
            t = Text()
            t.append(f"  [{item.get('classification', '')}] ", style="cyan")
            t.append(f"{item.get('name', '')} ", style="bold")
            t.append(f"({item.get('path', '')})", style="dim")
            self.say(t)
            if acts:
                self.say(f"      actions: {acts}", "green")

    def run_subsystem_cmd(self, arg: str) -> None:
        fn = getattr(self.backend, "run_subsystem", None)
        if not callable(fn):
            self.say("subsystem runner unavailable on this backend", "dim")
            return
        parts = arg.split(None, 2)
        if not parts:
            self.say("/run SUBSYSTEM [ACTION] [ARG]  (e.g. /run efl verify · /run nexus status · /run nexus reason GOAL · /repo lists all)", "dim")
            return
        sub = parts[0]
        act = parts[1] if len(parts) > 1 else "status"
        extra = parts[2].strip() if len(parts) > 2 else ""
        params: dict[str, str] = {}
        if extra:
            if sub.lower() in ("nexus", "harness_nexus") and act.lower() == "reason":
                params["goal"] = extra
            elif sub.lower() == "efl" and act.lower() == "trajectories":
                params["query"] = extra
            else:
                params["arg"] = extra
        jid = fn(sub, act, params or None) if params else fn(sub, act)
        self.say(f"  ◐ subsystem {sub}:{act} ({jid[:6]}) started · /job {jid[:6]} open", "dim")
        self.render_jobs()

    def show_bundled_tools(self) -> None:
        fn = getattr(self.backend, "bundled_tools", None)
        if not callable(fn):
            self.say("bundled tools list unavailable on this backend", "dim")
            return
        self.say("── Bundled Standalone Tools (tools/) ──", "bold cyan")
        for row in fn():
            st = "ok" if row.get("exists") else "missing"
            self.say(f"  {row.get('name', ''):<14} [{st}] {row.get('usage', '')} — {row.get('summary', '')}")

    def explain_build(self) -> None:
        """The latest finished build's explain(): its suites, the candidate x suite votes, the repairs and why
        the winner won. Builders without explain() leave it empty."""
        for summary in self.backend.jobs():
            if summary["kind"] in ("build", "builder") and summary["status"] == "done":
                result = (self.backend.job(summary["id"]) or {}).get("result") or {}
                text = result.get("explain") if isinstance(result, dict) else ""
                self.say(text if text and text.strip() else f"build {summary['id'][:6]} has no explanation "
                         "(this builder does not provide explain())")
                return
        self.say("no finished build yet · /build SPEC", "dim")

    @work(exclusive=True, group="doctor", thread=True)
    def run_doctor(self) -> None:
        try:
            d = self.backend.doctor()
        except Exception as exc:  # noqa: BLE001 - a failed probe is a result to show
            self.call_from_thread(self.say, f"doctor failed: {type(exc).__name__}: {exc}", "red")
            return
        self.call_from_thread(self.show_doctor, d)

    def show_doctor(self, d: dict) -> None:
        if not d.get("available"):
            self.say("kgirl doctor is not part of this build", "dim")
            return
        colours = {"OK": "green", "WARN": "yellow", "FAIL": "red"}
        for c in d.get("checks", []):
            t = Text()
            t.append(f"{c.get('status', '?'):<5}", style="bold " + colours.get(c.get("status"), ""))
            t.append(f"{c.get('name', '')}: ", style="bold")
            t.append(str(c.get("detail", "")))
            if c.get("fix"):
                t.append(f"\n      fix: {c['fix']}", style="dim")
            self.say(t)
        fails = sum(c.get("status") == "FAIL" for c in d.get("checks", []))
        self.say(f"  {len(d.get('checks', []))} checks · {fails} failing", "red" if fails else "green")

    @work(exclusive=True, group="code-now", thread=True)
    def show_code(self) -> None:
        st = self.backend.code()
        if not st.get("available"):
            msg = Text(f"no git checkout at {st.get('root')} to watch (set KGIRL_CODE)", style="dim")
        elif st.get("changed"):
            msg = Text(f"changed since start: {st.get('startup')} → {st.get('current')}; restart kgirl ui", style="yellow")
        else:
            msg = Text(f"running code matches {st.get('root')} ({st.get('startup')})", style="green")
        self.call_from_thread(self.say, msg)
        if st.get("changed"):
            self.call_from_thread(self.code_drifted, st)

    # ---------------------------------------------------------------- search
    @work(exclusive=True, group="search", thread=True)
    def code_search(self, q: str) -> None:
        hits = self.w("hits")
        self.call_from_thread(hits.clear)
        q = q.strip()
        if not q:
            return
        t0 = time.monotonic()
        try:
            res = self.backend.search(q)
        except Exception as exc:  # noqa: BLE001 - an unbuilt index is a state to show
            self.call_from_thread(hits.write, Text(f"search failed: {exc}", style="red"))
            return
        ms = (time.monotonic() - t0) * 1000
        words = [w for w in WORD.findall(q) if len(w) > 1]
        pat = re.compile("|".join(re.escape(w) for w in words), re.I) if words else None
        symbols, chunks = res.get("symbols") or [], res.get("chunks") or []
        out = [Text(f"{len(symbols)} symbols · {len(chunks)} chunks · {ms:.0f} ms", style="dim")]
        for s in symbols:
            t = Text()
            t.append(s.get("repo", ""), style="bold #e0855a")
            t.append(f":{s.get('path', '')}:{s.get('line', '')}", style="#9aa5ce")
            t.append(f"\n  {s.get('kind', '')} ", style="dim")
            t.append(s.get("qualname", ""), style="bold")
            if s.get("signature"):
                t.append(f"\n  {' '.join(str(s['signature']).split())[:120]}", style="#7f8699")
            out.append(t)
        for c in chunks:
            t = Text()
            t.append(c.get("repo", ""), style="bold #e0855a")
            t.append(f":{c.get('path', '')}:{c.get('start_line', '')}", style="#9aa5ce")
            if c.get("symbol"):
                t.append(f"\n  {c.get('kind', '')} ", style="dim")
                t.append(c["symbol"], style="bold")
            snippet = " ".join(str(c.get("text", "")).split())[:140]
            s = Text("\n  " + snippet, style="#7f8699")
            if pat is not None:
                for m in pat.finditer(snippet):
                    s.stylize("bold #ffd479", m.start() + 3, m.end() + 3)
            t.append_text(s)
            out.append(t)
        for t in out:
            self.call_from_thread(hits.write, t)
        self.call_from_thread(hits.scroll_home, animate=False)
