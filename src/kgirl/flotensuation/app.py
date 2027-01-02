"""FLoTENSUATION app: retro-RGB dual-mind console with full mouse text powers."""

from __future__ import annotations

import colorsys
import queue
from pathlib import Path

from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.color import Color
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Static, TabbedContent, TabPane

from . import help_text
from .background import BackgroundCache
from .capture import FORMATS, detect_format, read_index, save_capture
from .dual_source import DualSource, nll_series
from .modals import (ApprovalModal, ContextMenu, EditorModal, FormatModal, HelpModal, PreviewModal)
from .widgets import CapturesPanel, KInput, MindPane, SelectableLog, rainbow, sparkline, system_copy

TITLE = "FLoTENSUATION · kgirl dual-mind"


class Flotensuation(App):
    CSS = """
    Screen { layers: bg default; }
    #bg { layer: bg; width: 100%; height: 100%; }
    #title { height: 3; border: thick $primary; content-align: center middle; }
    #body { height: 1fr; }
    #chatzone { width: 2fr; border: thick $accent; padding: 0 1; }
    #chatlog { height: 1fr; }
    #minds { width: 2fr; border: thick $secondary; }
    #side { width: 1fr; border: thick $panel; padding: 0 1; }
    #statusline { height: auto; min-height: 3; border-top: solid $panel; }
    .motif { height: auto; max-height: 8; color: $text-disabled; overflow: hidden hidden; }
    .ledger { height: 1fr; }
    .panel-title { text-style: bold; color: $accent; }
    .row { height: auto; layout: horizontal; }
    .row Button { margin: 0 1 0 0; }
    """

    BINDINGS = [
        ("f1", "help", "Help"),
        ("f2", "beginner", "Beginner help"),
        ("f5", "bg_next", "Next wallpaper"),
        ("f6", "bg_prev", "Prev wallpaper"),
        ("ctrl+s", "capture", "Save selection"),
        ("ctrl+q", "quit", "Quit"),
    ]

    RAINBOW_EVERY = 0.15
    BG_EVERY = 20.0
    DUAL_EVERY = 2.0
    PUMP_EVERY = 0.05

    def __init__(self, backend, *, dual: DualSource | None = None,
                 wallpapers: Path | None = None, captures: Path | None = None,
                 assets: Path | None = None, beginner: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.backend = backend
        self.dual = dual
        self.captures = Path(captures) if captures else Path.home() / "fLOTENSUATION" / "enshitification"
        self.assets = Path(assets) if assets else Path.home() / "fLOTENSUATION" / "assets"
        self.cache = BackgroundCache(wallpapers)
        self.bg_index = 0
        self.phase = 0.0
        self.beginner = beginner
        self.inbox: queue.Queue = backend.events()
        self.conv = None
        self.chat_job = None
        self._stream = ""
        self._last_auto_copy = None

    def compose(self) -> ComposeResult:
        yield Static(id="bg")
        yield Static(id="title")
        with Horizontal(id="body"):
            with Vertical(id="chatzone"):
                yield SelectableLog(id="chatlog")
                yield KInput(placeholder="message kgirl… (Enter sends, long paste opens editor)",
                             id="prompt", long_paste=True)
            with TabbedContent(id="minds"):
                with TabPane("Mind A · learner", id="tab-a"):
                    yield MindPane("a", asset=self.assets / "ascii" / "mind-a.txt", id="mind-a")
                with TabPane("Mind B · harness", id="tab-b"):
                    yield MindPane("b", asset=self.assets / "ascii" / "mind-b.txt", id="mind-b")
            with Vertical(id="side"):
                yield CapturesPanel(id="captures")
                yield Static(id="statusline")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#title").border_title = TITLE
        self.set_interval(self.RAINBOW_EVERY, self.tick_rainbow)
        self.set_interval(self.BG_EVERY, self.action_bg_next)
        self.set_interval(self.PUMP_EVERY, self.pump)
        if self.dual is not None:
            self.set_interval(self.DUAL_EVERY, self.poll_dual)
        self.preload_backgrounds()
        self.show_background()
        self.apply_tooltips()
        self.refresh_captures()
        self.conv = self.backend.conversation()
        for turn in self.backend.history(self.conv):
            role = turn.get("role", "?")
            self.query_one("#chatlog", SelectableLog).write(
                Text(f"{role}: {turn.get('text', '')}", style="bold cyan" if role == "user" else ""))
        self.query_one("#prompt", KInput).focus()

    # ---- background + rainbow
    @work(thread=True, exclusive=True, group="bgcache")
    def preload_backgrounds(self) -> None:
        size = self.size
        self.cache.preload(max(size.width, 40), max(size.height, 12))
        self.call_from_thread(self.show_background)

    def show_background(self) -> None:
        if not self.cache.paths:
            return
        size = self.size
        path = self.cache.paths[self.bg_index % len(self.cache.paths)]
        frame = self.cache.frame(path, max(size.width, 40), max(size.height, 12))
        self.query_one("#bg", Static).update(frame)

    def action_bg_next(self) -> None:
        self.bg_index += 1
        self.show_background()

    def action_bg_prev(self) -> None:
        self.bg_index -= 1
        self.show_background()

    def tick_rainbow(self) -> None:
        self.phase = (self.phase + self.RAINBOW_EVERY / 14.0) % 1.0
        r, g, b = colorsys.hsv_to_rgb(self.phase, 0.8, 1.0)
        color = Color(int(r * 255), int(g * 255), int(b * 255))
        self.query_one("#title").styles.border = ("thick", color)
        self.query_one("#title", Static).update(rainbow(TITLE, self.phase))
        focused = self.focused
        if focused is not None:
            zone = focused
            while zone is not None and zone.id not in ("chatzone", "minds", "side"):
                zone = zone.parent
            if zone is not None:
                zone.styles.border = ("thick", color)

    # ---- dual polling
    @work(thread=True, exclusive=True, group="dual")
    def poll_dual(self) -> None:
        try:
            snap = self.dual.snapshot()
        except Exception as exc:  # noqa: BLE001 - probe failures are shown, never fatal
            snap = {"error": f"{type(exc).__name__}: {exc}"}
        self.call_from_thread(self.render_dual, snap)

    def render_dual(self, snap: dict) -> None:
        if snap.get("error"):
            self.query_one("#statusline", Static).update(Text(snap["error"], style="red"))
            return
        ma = snap.get("mind_a") or {}
        series = nll_series(ma)
        a = Text()
        a.append(f"generations: {ma.get('generations', 0)}\n", style="bold")
        a.append(f"active: {Path(ma.get('active_dir') or '—').name}\n")
        if series:
            a.append(f"NLL {sparkline(series)}  {series[-1]:.4f}\n", style="green")
        self.query_one("#mind-a", MindPane).render_stats(a)
        b = Text()
        for ev in snap.get("cycles") or []:
            kind = ev.get("event", "?")
            payload = ev.get("payload") or {}
            verdict = payload.get("verdict") or payload.get("status") or payload.get("accept")
            style = "green" if verdict in ("ACCEPT", "promoted", True) else "red" if verdict in ("REJECT", "rolled_back", False) else "yellow"
            b.append(f"{kind}: {verdict if verdict is not None else ''}\n", style=style)
        if not b.plain:
            b.append("no cycles yet — nightly autopilot at 02:30\n", style="dim")
        self.query_one("#mind-b", MindPane).render_stats(b)
        for mind, key in (("a", "tail"), ("b", "cycles")):
            lines = []
            for ev in (snap.get(key) or [])[-8:]:
                lines.append(Text(f"{ev.get('event', '?')} · {str(ev.get('payload', {}))[:90]}", style="dim"))
            self.query_one(f"#mind-{mind}", MindPane).render_ledger(lines)
        gpu = (snap.get("vram") or {}).get("gpu") or {}
        services = snap.get("services") or {}
        up = sum(1 for v in services.values() if v)
        st = Text()
        st.append(f"VRAM free {gpu.get('vram_free_mib', '?')} MiB · {gpu.get('temp_c', '?')}°C\n")
        st.append(f"services up {up}/{len(services)} · ledger {'OK' if snap.get('ledger_ok') else 'BROKEN'} "
                  f"{(snap.get('ledger_head') or '')[:12]}\n",
                  style="green" if snap.get("ledger_ok") else "red")
        self.query_one("#statusline", Static).update(st)

    # ---- chat pump
    def pump(self) -> None:
        for _ in range(500):
            try:
                ev = self.inbox.get_nowait()
            except queue.Empty:
                return
            try:
                self.handle_event(ev)
            except Exception as exc:  # noqa: BLE001
                self.query_one("#chatlog", SelectableLog).write(Text(f"(event error: {exc})", style="red"))

    def handle_event(self, ev: dict) -> None:
        kind = ev.get("type")
        log = self.query_one("#chatlog", SelectableLog)
        if kind == "job" and ev.get("job") == self.chat_job:
            e = ev.get("event") or {}
            if e.get("type") == "delta":
                self._stream += e.get("text", "")
                log.write(Text(e.get("text", "")))
        elif kind == "job_end" and ev.get("job") == self.chat_job:
            job = self.backend.job(ev.get("job")) or {}
            result = job.get("result") or {}
            final = (result.get("text") if isinstance(result, dict) else "") or self._stream
            if ev.get("status") == "error":
                log.write(Text(f"chat failed: {ev.get('error') or job.get('error')}", style="red"))
            elif final.strip():
                log.write(Text(final, style="bold"))
            self._stream = ""
            self.chat_job = None
        elif kind == "approval":
            self.push_screen(ApprovalModal(ev), lambda yes: self.backend.approve(ev.get("id"), bool(yes)))
        elif kind == "workspace":
            log.write(Text(f"· {ev.get('text', '')}", style="yellow"))

    def on_input_submitted(self, event) -> None:
        text = event.value.strip()
        if not text:
            return
        event.input.value = ""
        log = self.query_one("#chatlog", SelectableLog)
        log.write(Text(f"user: {text}", style="bold cyan"))
        self.chat_job = self.backend.chat(self.conv, text)
        self._stream = ""

    def on_kinput_long_paste(self, message: KInput.LongPaste) -> None:
        self.push_screen(EditorModal(message.text, source="paste"), self._editor_done)

    # ---- mouse powers
    def on_mouse_up(self, event: events.MouseUp) -> None:
        def grab() -> None:
            selected = self.screen.get_selected_text()
            if selected and selected != self._last_auto_copy:
                self._last_auto_copy = selected
                system_copy(selected)
                self.notify(f"copied selection ({len(selected)} chars)", timeout=2)
        self.call_after_refresh(grab)

    def on_mouse_down(self, event: events.MouseDown) -> None:
        if event.button != 3:
            return
        selected = self.screen.get_selected_text() or ""
        editable = self.focused is not None and hasattr(self.focused, "selected_text")
        actions = [("copy", "Copy"), ("select_all", "Select All"), ("edit", "Edit in editor"),
                   ("capture", "Save to enshittification…"), ("explain", "Explain (beginner)")]
        if editable:
            actions[1:1] = [("cut", "Cut"), ("paste", "Paste")]
        self.push_screen(ContextMenu(actions, at=(event.x, event.y)),
                         lambda act: self._context_action(act, selected))

    def _context_action(self, act: str | None, selected: str) -> None:
        if act is None:
            return
        focused = self.focused
        if act == "copy":
            if selected:
                system_copy(selected)
                self.notify("copied selection", timeout=2)
        elif act == "cut" and hasattr(focused, "selected_text"):
            system_copy(focused.selected_text)
            focused.delete_selection()
        elif act == "paste" and hasattr(focused, "insert_text_at_cursor"):
            import subprocess
            for cmd in (["wl-paste"], ["xclip", "-selection", "clipboard", "-o"], ["xsel", "--clipboard", "--output"]):
                try:
                    text = subprocess.run(cmd, capture_output=True, text=True, timeout=3, check=True).stdout
                    focused.insert_text_at_cursor(text)
                    break
                except (OSError, subprocess.SubprocessError):
                    continue
        elif act == "select_all" and hasattr(focused, "action_select_all"):
            focused.action_select_all()
        elif act == "edit":
            self.push_screen(EditorModal(selected or "", source="selection"), self._editor_done)
        elif act == "capture":
            self.start_capture(selected)
        elif act == "explain":
            self.notify(help_text.explain(selected or ""), timeout=8, title="Beginner help")

    def action_capture(self) -> None:
        self.start_capture(self.screen.get_selected_text() or "")

    def start_capture(self, text: str) -> None:
        if not text.strip():
            self.notify("select some text first (drag with the mouse)", severity="warning", timeout=3)
            return
        self.push_screen(FormatModal(detect_format(text)), lambda fmt: self._save_capture(text, fmt))

    def _save_capture(self, text: str, fmt: str | None) -> None:
        if fmt is None:
            return
        path = save_capture(text, "selection", fmt, self.captures)
        self.notify(f"saved to enshittification: {path.name}", timeout=4)
        self.refresh_captures()

    def _editor_done(self, result) -> None:
        if isinstance(result, tuple) and result[0] == "save":
            self._save_capture(result[1], detect_format(result[1]))

    def refresh_captures(self) -> None:
        self.query_one("#captures", CapturesPanel).refresh_index(read_index(self.captures))

    def on_list_view_selected(self, event) -> None:
        row = getattr(event.item, "capture_row", None)
        if row is not None:
            self.push_screen(PreviewModal(row, self.captures))

    # ---- help / beginner
    def action_help(self) -> None:
        self.push_screen(HelpModal())

    def action_beginner(self) -> None:
        self.beginner = not self.beginner
        self.apply_tooltips()
        self.notify(f"beginner hover help {'ON' if self.beginner else 'OFF'}", timeout=2)

    def apply_tooltips(self) -> None:
        for wid, tip in help_text.TOOLTIPS.items():
            try:
                widget = self.query_one(f"#{wid}")
            except Exception:  # noqa: BLE001 - widget may not exist in narrow layouts
                continue
            widget.tooltip = tip if self.beginner else None

    async def action_quit(self) -> None:
        self.exit()
