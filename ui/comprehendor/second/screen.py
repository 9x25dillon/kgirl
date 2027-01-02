"""Your mouse, keyboard and clipboard, when you ask for them.

Clicks and keys go through the desktop's own remote-control service (the XDG portal). KDE asks you once
whether that is all right, and you can take it back in System Settings. Nothing here needs administrator rights.
Longer text is pasted, and what was on your clipboard is put back.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import quote

_KEYS = {k: c for row, start in (("1234567890-=", 2), ("qwertyuiop[]", 16), ("asdfghjkl;'`", 30), ("\\zxcvbnm,./", 43))
         for c, k in enumerate(row, start)}
_KEYS |= {"escape": 1, "esc": 1, "backspace": 14, "tab": 15, "enter": 28, "return": 28, "space": 57, "capslock": 58,
          "home": 102, "up": 103, "page up": 104, "left": 105, "right": 106, "end": 107, "down": 108, "page down": 109,
          "insert": 110, "delete": 111, "print screen": 99, **{f"f{n}": 58 + n for n in range(1, 11)}, "f11": 87, "f12": 88}
_MODS = {"control": 29, "ctrl": 29, "shift": 42, "alt": 56, "super": 125, "meta": 125, "windows": 125}
_BUTTONS = {"left": 272, "right": 273, "middle": 274}
SPOTS = Path.home() / "fLOTENSUATION/enshitification"
_count = itertools.count(1)


def _name() -> str:
    """A name not used before on this connection."""
    return f"second{os.getpid()}_{next(_count)}"


class NoHands(Exception):
    """Why a click or key couldn't be sent, in words for the person."""


class Portal:
    """One remote-control session with the desktop, opened at the first click and kept."""

    NAME, PATH = "org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop"
    FACE = "org.freedesktop.portal.RemoteDesktop"

    def __init__(self, token_file: Path):
        self.token_file, self.session, self.bus = Path(token_file), None, None
        self.lock = threading.RLock()

    def _ask(self, method, signature, before, options, seconds):
        from gi.repository import Gio, GLib

        name = _name()
        sender = self.bus.get_unique_name()[1:].replace(".", "_")
        where = f"{self.PATH}/request/{sender}/{name}"
        answer, around = [], GLib.MainContext.new()
        around.push_thread_default()
        try:
            sub = self.bus.signal_subscribe(self.NAME, "org.freedesktop.portal.Request", "Response", where, None,
                                            Gio.DBusSignalFlags.NONE, lambda *a: answer.append(a[5].unpack()))
            options = {**options, "handle_token": GLib.Variant("s", name)}
            self.bus.call_sync(self.NAME, self.PATH, self.FACE, method, GLib.Variant(signature, (*before, options)),
                               None, Gio.DBusCallFlags.NONE, 10000, None)
            end = time.monotonic() + seconds
            while not answer and time.monotonic() < end:
                around.iteration(False) or time.sleep(0.02)
            self.bus.signal_unsubscribe(sub)
        finally:
            around.pop_thread_default()
        if not answer:
            raise NoHands("Your desktop asked whether I may use the mouse and keyboard, and nobody answered.")
        if answer[0][0] != 0:
            raise NoHands("I don't have permission to use the mouse and keyboard. Ask me again if you change your mind.")
        return answer[0][1]

    def open(self):
        with self.lock:
            if self.session:
                return
            try:
                from gi.repository import Gio, GLib
            except ImportError:
                raise NoHands("I need the python-gobject package to click and type.") from None
            try:
                self.bus = self.bus or Gio.bus_get_sync(Gio.BusType.SESSION, None)
                made = self._ask("CreateSession", "(a{sv})", (), {"session_handle_token": GLib.Variant("s", _name())}, 10)
                session = made["session_handle"]
                want = {"types": GLib.Variant("u", 3), "persist_mode": GLib.Variant("u", 2)}
                if self.token_file.exists():
                    want["restore_token"] = GLib.Variant("s", self.token_file.read_text().strip())
                self._ask("SelectDevices", "(oa{sv})", (session,), want, 10)
                got = self._ask("Start", "(osa{sv})", (session, ""), {}, 60)
            except GLib.Error as e:
                raise NoHands(f"Your desktop won't let me click or type: {e.message}") from None
            if kept := got.get("restore_token"):
                self.token_file.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "w") as f:
                    f.write(kept)
            self.session = session

    def send(self, method, signature, *values):
        from gi.repository import Gio, GLib

        with self.lock:
            for again in (True, False):
                self.open()
                try:
                    self.bus.call_sync(self.NAME, self.PATH, self.FACE, method,
                                       GLib.Variant("(oa{sv}" + signature + ")", (self.session, {}, *values)),
                                       None, Gio.DBusCallFlags.NONE, 5000, None)
                    return
                except GLib.Error as e:
                    self.session = None  # it was closed from outside: open it again once
                    if not again:
                        raise NoHands(f"Your desktop won't let me click or type: {e.message}") from None


class Screen:
    def __init__(self, home: Path, portal=None, clip=None, page=None, spots=SPOTS):
        self.portal = portal or Portal(Path(home) / "hands-token")
        self.clip, self.page, self.spots = clip or Clipboard(), page or _page, Path(spots)
        self.dictating = False
        self.ready = lambda: None                 # called once before each click, key or paste you ask for

    # ---- the smallest things ----
    def press(self, *codes):
        self.ready()
        for c in codes:
            self.portal.send("NotifyKeyboardKeycode", "iu", c, 1)
        for c in reversed(codes):
            self.portal.send("NotifyKeyboardKeycode", "iu", c, 0)

    def click(self, button="left", times=1):
        self.ready()
        for _ in range(times):
            for state in (1, 0):
                self.portal.send("NotifyPointerButton", "iu", _BUTTONS[button], state)
            time.sleep(0.05)

    def put(self, text):
        """Paste text where the keyboard is, then give the clipboard back."""
        self.ready()
        had = self.clip.read()
        self.clip.write(text)
        time.sleep(0.15)
        self.press(_MODS["shift"], _KEYS["insert"])  # pastes in editors, browsers and terminals alike
        time.sleep(0.5)
        if had is not None:
            self.clip.write(had)

    def chosen(self) -> str:
        return (self.clip.read(primary=True) or "").strip()

    # ---- what you can ask for ----
    def order(self, text, last="", draft=""):
        """(what to do, words for it if it needs a yes) for one request, or None if it isn't about the screen."""
        raw = " ".join((text or "").strip().split())
        t = re.sub(r"^(?:please |can you |could you |kgirl,? )+", "", raw.lower().rstrip(".!? ")).removesuffix(" please")
        if self.dictating:
            if re.fullmatch(r"(?:stop|end|finish)(?: the)? (?:dictating|dictation|typing)", t):
                self.dictating = False
                return lambda: "I've stopped typing what you say.", ""
            if t in ("new line", "next line"):
                return lambda: self.press(_KEYS["enter"]) or "New line.", ""
            if t == "new paragraph":
                return lambda: (self.press(_KEYS["enter"]), self.press(_KEYS["enter"])) and "New paragraph.", ""
            return lambda: self.put(raw + " ") or "Typed.", ""
        if re.fullmatch(r"(?:start |begin )?(?:dictating|dictation|dictate|take dictation|type what i say)", t):
            return self._dictate, ""
        if m := re.fullmatch(r"(?:(left|right|middle|double)[ -]?)?click(?: here| there| it| that)?", t):
            how = m[1] or "left"
            return lambda: self.click("left" if how == "double" else how, 2 if how == "double" else 1) or "Clicked.", ""
        if re.fullmatch(r"copy(?: this| that| it| (?:the |my )?selection| what i(?:'ve)? selected)?", t):
            return self._copy, ""
        if re.fullmatch(r"paste(?: this| that| it)?(?: here| there)?", t):
            return lambda: self.press(_MODS["shift"], _KEYS["insert"]) or "Pasted.", ""
        for words, keys, said in (("cut(?: this| that| it)?", ("ctrl", "x"), "Cut."),
                                  ("select (?:all|everything)", ("ctrl", "a"), "Selected."),
                                  ("undo(?: this| that| it)?", ("ctrl", "z"), "Undone."),
                                  ("new tab", ("ctrl", "t"), "New tab."),
                                  ("close (?:this |the )?tab", ("ctrl", "w"), "Closed that tab."),
                                  ("save(?: the| this)? file", ("ctrl", "s"), "Saved.")):
            if re.fullmatch(words, t):
                codes = [_MODS.get(k) or _KEYS[k] for k in keys]
                return lambda c=codes, s=said: self.press(*c) or s, ""
        if re.fullmatch(r"(?:save|capture|ensh?itt?if(?:y|ication)) (?:this|that|(?:the |my )?selection|what i(?:'ve)? selected)"
                        r"|ensh?itt?if(?:y|ication)", t):
            return self._capture, ""
        if re.fullmatch(r"read (?:me )?(?:this|that|(?:the |my )?selection|what i(?:'ve)? selected)(?: to me| aloud| out loud)?", t):
            return lambda: self.chosen() or "Nothing is selected.", ""
        if m := re.fullmatch(r"scroll (up|down)(?: (a little|a lot))?", t):
            steps = {"a little": 2, "a lot": 15}.get(m[2], 6) * (1 if m[1] == "down" else -1)
            return lambda: self.ready() or self.portal.send("NotifyPointerAxisDiscrete", "ui", 0, steps) or "Scrolled.", ""
        if (m := re.fullmatch(r"(?:press|hit) (.+)", t)) and (codes := keys_in(m[1])):
            return lambda: self.press(*codes) or f"Pressed {m[1]}.", ""
        if re.fullmatch(r"(?:send|post|submit|publish) (?:it|this|that|the (?:email|message|post|reply|comment))", t):
            return lambda: self.press(_MODS["ctrl"], _KEYS["enter"]) or "I pressed send. Check that it went.", \
                "send what's written in the window in front"
        if re.fullmatch(r"(?:type|put|write|insert) (?:that|it|this)(?: in| here| there| down)*", t):
            words = draft or last
            return (lambda: self.put(words) or "Typed.") if words else (lambda: "I haven't written anything yet."), ""
        if m := re.fullmatch(r"(?:please )?type[:,]? (.+)", raw, re.I | re.S):
            return lambda: self.put(m[1]) or "Typed.", ""
        if re.fullmatch(r"(?:open|check|show me)(?: my)? (?:e-?mails?|inbox|gmail)", t):
            return lambda: self.page("https://mail.google.com/") or "Your mail is opening.", ""
        if m := re.fullmatch(r"(?:(?:write|send|start|compose|new) )*(?:an? )?(?:new )?e-?mail (?:to )?(\S+@[^\s,:]+)[,:]?"
                             r"(?: about (.+?))?(?:[,:]? (?:saying|that says)[,:]? (.+))?", raw, re.I | re.S):
            return lambda: self._mail(m[1], m[2] or "", m[3] or ""), ""
        if m := re.fullmatch(r"(?:switch|change) (?:over )?to (?:the |my )?(?!.*\bmodel$)(.+?)(?: window)?", t):
            return lambda: self._window(m[1], "switch"), ""
        if m := re.fullmatch(r"(minimi[sz]e|maximi[sz]e|close) (?:this|that|the)(?: window)?(?: in front)?", t):
            return lambda: self._window("", m[1][:5]), ""
        if m := re.fullmatch(r"(?:click|press|push)(?: on)? (?:the )?(.+?)(?: button| link| tab| menu)?", t):
            return lambda: self.ready() or push(m[1]), ""
        return None

    def _dictate(self):
        self.portal.open()
        self.dictating = True
        return "Click where it should go, then talk. I'll type what you say until you say “stop dictating”."

    def _copy(self):
        if words := self.chosen():
            self.clip.write(words)
        else:
            self.press(_MODS["ctrl"], _KEYS["c"])
        return "Copied."

    def _capture(self):
        words = self.chosen()
        if not words:
            return "Select some text first."
        import nexus_seam

        source = nexus_seam.kgirl_source()
        if source is None:
            return "I can't find kgirl on this computer."
        done = subprocess.run([str(nexus_seam.DEFAULT_PYTHON), "-B", "-c",
                               "import sys; from pathlib import Path; from kgirl.flotensuation.capture import save_capture; "
                               "print(save_capture(sys.stdin.read(), 'second', 'auto', Path(sys.argv[1])))", str(self.spots)],
                              input=words, capture_output=True, text=True, timeout=20, check=False,
                              env={**os.environ, "PYTHONPATH": str(source)})
        return f"Saved as {done.stdout.strip()}." if done.returncode == 0 else "I couldn't save that."

    def _mail(self, to, about, body):
        self.page(f"https://mail.google.com/mail/?view=cm&fs=1&to={quote(to)}&su={quote(about)}&body={quote(body)}")
        return "The email is written and opening. Read it, then say “send it”."

    def _window(self, name, what):
        if window(name, what):
            return f"Here's {name}." if what == "switch" else "Done."
        return f"I can't find a window called {name}." if name else "No window is in front."


def keys_in(words: str) -> list[int] | None:
    """Key codes for words like "control shift t" or "page down", or None."""
    left, codes = words.replace("+", " ").replace(" and ", " ").replace(" key", "").split(), []
    while left and left[0] in _MODS:
        codes.append(_MODS[left.pop(0)])
    last = " ".join(left)
    if last in _KEYS:
        return [*codes, _KEYS[last]]
    return codes if codes and not last else None


class Clipboard:
    def read(self, primary=False):
        try:
            got = subprocess.run(["wl-paste", "-n", "-t", "text", *(["-p"] if primary else [])], capture_output=True, timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return got.stdout.decode(errors="replace") if got.returncode == 0 else None

    def write(self, text):
        if shutil.which("wl-copy") is None:
            raise NoHands("I need the wl-clipboard package for that.")
        subprocess.run(["wl-copy"], input=text.encode(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3, check=True)


def _page(url):
    subprocess.Popen(["xdg-open", url], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def window(name: str, what: str) -> bool:
    """Ask KWin to bring a window forward, or to change the one in front."""
    from gi.repository import Gio, GLib

    act = {"switch": "workspace.activeWindow=w", "minim": "w.minimized=true", "maxim": "w.setMaximize(true,true)",
           "close": "w.closeWindow()"}[what]
    mark = _name()
    pick = ("(f=>workspace.stackingOrder.filter(f(w=>w.caption)).pop()||workspace.stackingOrder.filter(f(w=>w.resourceClass)).pop())"
            "(g=>w=>w.normalWindow&&String(g(w)).toLowerCase().includes(%s))" % json.dumps(name)   # its title first, then its program
            if name else "workspace.activeWindow")
    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
    seen, around = [], GLib.MainContext.new()

    def call(method, args):
        bus.call_sync("org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting", method, args, None, Gio.DBusCallFlags.NONE, 4000, None)

    around.push_thread_default()
    face = Gio.DBusNodeInfo.new_for_xml(
        "<node><interface name='o.s'><method name='r'><arg type='s' direction='in'/></method></interface></node>").interfaces[0]
    spot = bus.register_object(f"/{mark}", face, lambda *a: (seen.append(a[5].unpack()[0]), a[6].return_value(None)))
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", prefix="second-") as f:
            f.write(f"const w={pick};const y=!!(w&&w.normalWindow);if(y){{{act}}}"
                    f"callDBus('{bus.get_unique_name()}','/{mark}','o.s','r',y?'y':'n');")
            f.flush()
            call("loadScript", GLib.Variant("(ss)", (f.name, mark)))
            call("start", None)
            end = time.monotonic() + 3
            while not seen and time.monotonic() < end:
                around.iteration(False) or time.sleep(0.02)
            call("unloadScript", GLib.Variant("(s)", (mark,)))
    finally:
        bus.unregister_object(spot)
        around.pop_thread_default()
    return seen == ["y"]


_PUSH = r"""
import sys, time, gi
gi.require_version("Atspi", "2.0")
from gi.repository import Atspi
want, end, near = sys.argv[1].lower(), time.time() + 6, []
def walk(a, deep=0):
    if time.time() > end or deep > 40: return
    for i in range(min(a.get_child_count(), 400)):
        c = a.get_child_at_index(i)
        if c is None: continue
        name = (c.get_name() or "").replace("&", "").strip().lower()
        if want in name and len(name) < len(want) + 25:
            act = c.get_action_iface()
            if c.get_state_set().contains(Atspi.StateType.SHOWING) and act and act.get_n_actions():
                near.append((name != want, len(name), len(near), act))
                if name == want: return
        walk(c, deep + 1)
d = Atspi.get_desktop(0)
for i in range(d.get_child_count()):
    app = d.get_child_at_index(i)
    for j in range(app.get_child_count() if app else 0):
        w = app.get_child_at_index(j)
        if w and w.get_state_set().contains(Atspi.StateType.ACTIVE): walk(w)
if near:
    near.sort(key=lambda n: n[:3])
    print("y" if near[0][3].do_action(0) else "n")
"""


def push(name: str) -> str:
    """Press the button, link or menu with this name in the window in front."""
    try:
        done = subprocess.run(["/usr/bin/python3", "-c", _PUSH, name], capture_output=True, text=True, timeout=12)
    except subprocess.TimeoutExpired:
        done = None
    if done and done.stdout.strip() == "y":
        return f"Pressed {name}."
    return f"I can't see anything called “{name}” in that window. Point at it and say “click”."
