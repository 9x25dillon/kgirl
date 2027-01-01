"""Widgets for FLoTENSUATION. SelectableLog/KInput/system_copy/rainbow are carried over from
kgirl.harness.ui.app (the proven selection + clipboard machinery), kept here so this package
stays import-light and the old UI is untouched."""

from __future__ import annotations

import colorsys
import os
import shutil
import subprocess
from pathlib import Path

from rich.segment import Segment
from rich.text import Text
from textual import events
from textual.message import Message
from textual.strip import Strip
from textual.widgets import Input, ListView, ListItem, Label, RichLog, Static

LONG_PASTE = 2000


def system_copy(text: str) -> bool:
    """Desktop clipboard via wl-copy / xclip / xsel / pbcopy. KGIRL_UI_NO_CLIPBOARD=1 disables (tests)."""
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
    """RichLog with mouse drag-selection, highlight, and get_selection (from harness.ui.app)."""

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
    """Input that hands long/multi-line pastes to the app instead of truncating (from harness.ui.app)."""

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
            event.prevent_default()
            self.post_message(self.LongPaste(self.value + text))
            self.value = ""
        elif multi:
            event.stop()
            event.prevent_default()
            self.insert_text_at_cursor(" ".join(text.split()))


def rainbow(line: str, phase: float, spread: float = 0.022, sat: float = 0.75, val: float = 1.0) -> Text:
    out = Text()
    for i, ch in enumerate(line):
        if ch == " ":
            out.append(ch)
            continue
        r, g, b = colorsys.hsv_to_rgb((phase + i * spread) % 1.0, sat, val)
        out.append(ch, style=f"bold #{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}")
    return out


def sparkline(values: list[float]) -> str:
    if not values:
        return ""
    bars = "▁▂▃▄▅▆▇█"
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return "".join(bars[min(7, int((v - lo) / span * 7))] for v in values)


class MindPane(Static):
    """One mind's panel: motif header, stats line, ledger tail (selectable)."""

    def __init__(self, mind: str, asset: Path | None = None, **kwargs):
        super().__init__(**kwargs)
        self.mind = mind
        self.asset = asset

    def compose(self):
        if self.asset and self.asset.is_file():
            yield Static(self.asset.read_text(encoding="utf-8"), id=f"motif-{self.mind}", classes="motif")
        yield Static(id=f"stats-{self.mind}")
        yield SelectableLog(id=f"ledger-{self.mind}", classes="ledger")

    def render_stats(self, text: Text) -> None:
        self.query_one(f"#stats-{self.mind}", Static).update(text)

    def render_ledger(self, lines: list[Text]) -> None:
        log = self.query_one(f"#ledger-{self.mind}", SelectableLog)
        log.clear()
        for line in lines:
            log.write(line)


class CapturesPanel(Static):
    """Enshittification index browser."""

    def compose(self):
        yield Label("enshitification captures", classes="panel-title")
        yield ListView(id="captures-list")

    def refresh_index(self, rows: list[dict]) -> None:
        lv = self.query_one("#captures-list", ListView)
        lv.clear()
        for row in reversed(rows):
            item = ListItem(Label(f"{row.get('time', '')[:16]} · {row.get('format', '?'):8s} · {row.get('preview', '')[:48]}"))
            item.capture_row = row  # type: ignore[attr-defined]
            lv.append(item)
