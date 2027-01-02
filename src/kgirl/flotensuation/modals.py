"""Modal screens: right-click context menu, format picker, editor, preview, help, approval."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, ListView, ListItem, Static, TextArea

from . import help_text
from .widgets import system_copy


class ContextMenu(ModalScreen):
    """Right-click menu. Dismisses with the chosen action id (or None)."""

    CSS = """
    ContextMenu { background: transparent; align: left top; }
    #menu-box { width: 42; height: auto; border: thick $accent; background: $panel; padding: 0 1; }
    """

    def __init__(self, actions: list[tuple[str, str]], at: tuple[int, int] = (0, 0), **kwargs):
        super().__init__(**kwargs)
        self.actions = actions
        self.at = at

    def compose(self) -> ComposeResult:
        with Vertical(id="menu-box"):
            yield ListView(*[ListItem(Label(label), id=act) for act, label in self.actions])

    def on_mount(self) -> None:
        left, top = self.at
        box = self.query_one("#menu-box")
        box.styles.margin = (max(0, top), 0, 0, max(0, left))

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        self.dismiss(event.item.id)


class FormatModal(ModalScreen):
    """Capture format override; preselects the detected format."""

    CSS = """
    FormatModal { align: center middle; }
    #fmt-box { width: 40; height: auto; border: thick $accent; background: $panel; padding: 1; }
    """

    def __init__(self, detected: str, **kwargs):
        super().__init__(**kwargs)
        self.detected = detected

    def compose(self) -> ComposeResult:
        with Vertical(id="fmt-box"):
            yield Label(f"Save capture as (detected: {self.detected}):")
            yield ListView(*[ListItem(Label(f), id=f) for f in
                             ("python", "json", "markdown", "patch", "txt")], id="fmt-list")

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        self.dismiss(event.item.id)


class EditorModal(ModalScreen):
    """Full mouse edit/copy/paste on any text; save straight to enshittification."""

    CSS = """
    EditorModal { align: center middle; }
    #edit-box { width: 90%; height: 80%; border: thick $accent; background: $panel; padding: 1; }
    #edit-area { height: 1fr; }
    """

    def __init__(self, text: str, source: str = "editor", **kwargs):
        super().__init__(**kwargs)
        self.text = text
        self.source = source

    def compose(self) -> ComposeResult:
        with Vertical(id="edit-box"):
            yield TextArea(self.text, id="edit-area")
            with Vertical(classes="row"):
                yield Button("Copy", id="edit-copy")
                yield Button("Save to enshittification", id="edit-save")
                yield Button("Close", id="edit-close")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        area = self.query_one("#edit-area", TextArea)
        if event.button.id == "edit-copy":
            system_copy(area.text)
            self.app.notify("copied editor text", timeout=2)
        elif event.button.id == "edit-save":
            self.dismiss(("save", area.text))
            return
        else:
            self.dismiss(None)


class PreviewModal(ModalScreen):
    CSS = """
    PreviewModal { align: center middle; }
    #prev-box { width: 80%; height: 70%; border: thick $accent; background: $panel; padding: 1; }
    """

    def __init__(self, row: dict, root, **kwargs):
        super().__init__(**kwargs)
        self.row = row
        self.root = root

    def compose(self) -> ComposeResult:
        from pathlib import Path
        path = Path(self.root) / self.row.get("file", "")
        body = path.read_text(encoding="utf-8") if path.is_file() else "(file missing)"
        with Vertical(id="prev-box"):
            yield Static(body[:8000], id="prev-body")
            with Vertical(classes="row"):
                yield Button("Copy", id="prev-copy")
                yield Button("Open", id="prev-open")
                yield Button("Close", id="prev-close")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        from pathlib import Path
        import subprocess
        path = Path(self.root) / self.row.get("file", "")
        if event.button.id == "prev-copy":
            system_copy(path.read_text(encoding="utf-8") if path.is_file() else "")
            self.app.notify("copied capture", timeout=2)
        elif event.button.id == "prev-open":
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.dismiss(None)


class HelpModal(ModalScreen):
    CSS = """
    HelpModal { align: center middle; }
    #help-box { width: 80%; height: 80%; border: thick $accent; background: $panel; padding: 1; }
    """

    def compose(self) -> ComposeResult:
        with Vertical(id="help-box"):
            yield Static(
                "[b]FLoTENSUATION keys[/b]\n"
                "  tab / shift+tab  move between zones      Enter  send chat\n"
                "  F1  this help                            F2  beginner hover help on/off\n"
                "  F5 / F6  next / previous wallpaper       ctrl+s  save selection to enshittification\n"
                "  ctrl+q  quit                             right-click  context menu on any text\n\n"
                "[b]mouse[/b]\n"
                "  drag over chat / ledger / code to select (copies when you let go)\n"
                "  right-click: Copy · Cut · Paste · Select All · Edit · Save capture · Explain\n\n"
                "[b]the two minds[/b]\n"
                "  Mind A evolves from verified data; Mind B gates every change with measured\n"
                "  evidence (TEMPER G0–G4 + judge). Nothing promotes without a green gate;\n"
                "  every decision lands in a hash-chained ledger.\n\n"
                "[b]glossary[/b]\n" + "\n".join(f"  [b]{k}[/b] — {v}" for k, v in help_text.GLOSSARY.items()),
                id="help-body",
            )
            yield Button("Close", id="help-close")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(None)


class ApprovalModal(ModalScreen):
    CSS = """
    ApprovalModal { align: center middle; }
    #appr-box { width: 70; height: auto; border: thick $warning; background: $panel; padding: 1; }
    """

    def __init__(self, ev: dict, **kwargs):
        super().__init__(**kwargs)
        self.ev = ev

    def compose(self) -> ComposeResult:
        with Vertical(id="appr-box"):
            yield Static(f"kgirl asks approval:\n{self.ev.get('text') or self.ev.get('summary') or self.ev}", id="appr-text")
            with Vertical(classes="row"):
                yield Button("Allow", id="appr-allow", variant="success")
                yield Button("Deny", id="appr-deny", variant="error")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "appr-allow")
