"""Desktop & Workstation Controller: kgirl's hands on the local Linux machine.

Gives `Mind`, `Console`, `kgirl ui`, `kgirl chat`, and MCP safe, real-world control over the user's
desktop session — even when no code repository workspace is attached (for example when launched from `~`):

  - `open_app`     discover `.desktop` entries across `/usr/share/applications`, `~/.local/share/applications`,
                   and Flatpak/Snap exports (plus known GUI binaries in `PATH`), and spawn them detached in a
                   new session (`start_new_session=True`) with Wayland/X11/PipeWire/D-Bus env preserved so
                   apps like `spotify-launcher`, `firefox`, `dolphin`, `vlc`, `alacritty`, or `blender` open
                   immediately without blocking kgirl.
  - `media`        control Spotify or any active MPRIS2 player (`org.mpris.MediaPlayer2.*`) over session D-Bus
                   (`play`, `pause`, `toggle`, `next`, `previous`, `stop`, `status`, `open_uri`), auto-launching
                   Spotify first when asked to play on Spotify while closed.
  - `volume`       read or adjust system audio volume and mute state via PipeWire (`wpctl`) or PulseAudio (`pactl`).
  - `open_url`     open `https://`, `http://`, `spotify:`, or non-secret local folders/files via `xdg-open`.
  - `notify`       show a native desktop notification banner via `notify-send`.
  - `system_info`  inspect installed desktop applications, running user processes, GPU/RAM/disk, or audio sinks.
  - `host_run`     execute user-approved workstation commands (foreground bounded output, or detached background
                   processes) while enforcing hard safety boundaries via `atlas.secrets` and `agent_service.policy`.

Every action appends an `AuditEvent` so `kgirl ui`, `kgirl console`, and `kgirl chat` show exact provenance.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import socket
import sqlite3
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..agent_service.policy import (
    _HARD_DENY_BINS,
    _is_same_or_child,
    _porter_db_path,
    _session_alive,
)
from ..atlas.secrets import secret_reason
from ..jev.code_env import _SECRET_ENV, _loose_replace
from .floors import check_action_floors, check_protected_path
from .workspace import (
    LOOK_OUTPUT,
    READ_LINES,
    RUN_OUTPUT,
    WRITE_BYTES,
    AuditEvent,
    Confirm,
    Notify,
    WorkspaceError,
    has_shell_operator,
)

_FIELD_CODES = re.compile(r"%[fFuUdDnNickvm%]")
_SAFE_URI_SCHEMES = ("https://", "http://", "spotify:", "mailto:")
_DOTENV_NAME = re.compile(r"^\.env(\..+)?$", re.I)

_ALWAYS_BLOCKED_BINS = _HARD_DENY_BINS - {"rm", "kill", "sh", "bash", "zsh", "fish"}

_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "spotify": ("spotify-launcher", "com.spotify.Client", "spotify"),
    "music": ("spotify-launcher", "org.strawberrymusicplayer.strawberry", "vlc"),
    "browser": ("brave-browser", "firefox", "floorp", "chromium", "org.kde.falkon"),
    "brave": ("brave-browser", "brave"),
    "chrome": ("chromium", "google-chrome"),
    "files": ("org.kde.dolphin", "dolphin"),
    "file manager": ("org.kde.dolphin", "dolphin"),
    "terminal": ("Alacritty", "org.kde.konsole", "alacritty", "konsole"),
    "editor": ("org.kde.kate", "code-oss", "kate"),
    "vscode": ("code-oss", "code"),
    "code": ("code-oss", "code"),
    "obs": ("com.obsproject.Studio", "obs"),
    "bitwig": ("com.bitwig.BitwigStudio", "bitwig-studio"),
    "ardour": ("ardour9", "ardour8", "ardour"),
    "reaper": ("cockos-reaper", "reaper"),
    "calculator": ("org.kde.kcalc", "kcalc"),
    "settings": ("systemsettings", "kdesystemsettings"),
    "system monitor": ("org.kde.plasma-systemmonitor", "btop", "htop"),
    "screenshots": ("org.kde.spectacle", "spectacle"),
}


def desktop_env() -> dict[str, str]:
    """Environment for desktop & workstation subprocesses: secrets scrubbed, display/audio/D-Bus preserved."""
    env = {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}
    uid = os.getuid()
    runtime_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
    if Path(runtime_dir).is_dir():
        env.setdefault("XDG_RUNTIME_DIR", runtime_dir)
        bus_sock = Path(runtime_dir) / "bus"
        if bus_sock.exists():
            env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={bus_sock}")
        if not env.get("WAYLAND_DISPLAY"):
            for cand in ("wayland-0", "wayland-1"):
                if (Path(runtime_dir) / cand).exists():
                    env["WAYLAND_DISPLAY"] = cand
                    break
    if not env.get("DISPLAY") and Path("/tmp/.X11-unix/X0").exists():
        env.setdefault("DISPLAY", ":0")
    return env


def _protected_path_reason(raw: str) -> str | None:
    """Check whether `raw` points at a protected home folder, dotenv file, or secret filename."""
    return check_protected_path(raw)


@dataclass(frozen=True)
class DesktopApp:
    desktop_id: str  # e.g. "spotify-launcher"
    name: str  # e.g. "Spotify (Launcher)"
    generic_name: str  # e.g. "Music Player"
    exec_line: str  # e.g. "spotify-launcher %U"
    try_exec: str
    wm_class: str
    categories: str
    terminal: bool
    no_display: bool
    path: Path

    def build_argv(self, uri: str | None = None) -> list[str]:
        raw_tokens = shlex.split(self.exec_line)
        argv: list[str] = []
        placed_uri = False
        for tok in raw_tokens:
            if tok in ("%u", "%U", "%f", "%F"):
                if uri:
                    argv.append(uri)
                    placed_uri = True
                continue
            cleaned = _FIELD_CODES.sub("", tok).strip()
            if cleaned:
                argv.append(cleaned)
        if uri and not placed_uri and argv:
            argv.append(uri)
        return argv


def _application_dirs() -> list[Path]:
    dirs = [
        Path.home() / ".local" / "share" / "applications",
        Path("/var/lib/flatpak/exports/share/applications"),
        Path("/var/lib/snapd/desktop/applications"),
        Path("/usr/local/share/applications"),
        Path("/usr/share/applications"),
    ]
    return [d for d in dirs if d.is_dir()]


def parse_desktop_file(path: Path) -> DesktopApp | None:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    in_entry = False
    fields: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            if in_entry:
                break
            in_entry = line == "[Desktop Entry]"
            continue
        if in_entry and "=" in line:
            k, v = line.split("=", 1)
            key = k.strip()
            if "[" not in key and key not in fields:
                fields[key] = v.strip()
    if fields.get("Type") != "Application" or not fields.get("Exec"):
        return None
    if fields.get("Hidden", "").lower() == "true":
        return None
    return DesktopApp(
        desktop_id=path.stem,
        name=fields.get("Name") or path.stem,
        generic_name=fields.get("GenericName") or "",
        exec_line=fields["Exec"],
        try_exec=fields.get("TryExec") or "",
        wm_class=fields.get("StartupWMClass") or "",
        categories=fields.get("Categories") or "",
        terminal=fields.get("Terminal", "").lower() == "true",
        no_display=fields.get("NoDisplay", "").lower() == "true",
        path=path,
    )


def discover_apps(extra_dirs: list[Path] | None = None) -> list[DesktopApp]:
    seen: set[str] = set()
    apps: list[DesktopApp] = []
    dirs = list(extra_dirs) if extra_dirs is not None else _application_dirs()
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.desktop")):
            if p.stem in seen:
                continue
            app = parse_desktop_file(p)
            if app is None:
                continue
            if app.try_exec and not (
                os.path.isabs(app.try_exec) and os.access(app.try_exec, os.X_OK)
            ):
                if not shutil.which(app.try_exec):
                    continue
            seen.add(p.stem)
            apps.append(app)
    return apps


def match_app(query: str, apps: list[DesktopApp]) -> list[DesktopApp]:
    q = (query or "").strip().lower()
    if not q:
        return [a for a in apps if not a.no_display]
    q_stem = q[:-8] if q.endswith(".desktop") else q
    alias_targets = [t.lower() for t in _APP_ALIASES.get(q_stem, ())]

    scored: list[tuple[int, DesktopApp]] = []
    for app in apps:
        did = app.desktop_id.lower()
        name = app.name.lower()
        gname = app.generic_name.lower()
        wmc = app.wm_class.lower()
        built = app.build_argv()
        argv0 = Path(built[0]).name.lower() if built else ""
        score = 0
        if did == q_stem or name == q_stem or argv0 == q_stem or wmc == q_stem:
            score = 100
        elif did in alias_targets or argv0 in alias_targets:
            idx = (
                alias_targets.index(did)
                if did in alias_targets
                else alias_targets.index(argv0)
            )
            score = 95 - idx
        elif (
            did.startswith(q_stem)
            or name.startswith(q_stem)
            or argv0.startswith(q_stem)
        ):
            score = 82
        elif any(
            part == q_stem
            for part in re.split(r"[.\-_ ()]+", f"{did} {name} {wmc} {argv0}")
        ):
            score = 75
        elif q_stem in did or q_stem in name or q_stem in wmc or q_stem in argv0:
            score = 60
        elif q_stem in gname or q_stem in app.categories.lower():
            score = 40
        if score > 0:
            if app.no_display and score < 90:
                score -= 25
            if app.terminal and score < 90:
                score -= 5
            scored.append((score, app))
    scored.sort(key=lambda item: (-item[0], len(item[1].name), item[1].name.lower()))
    return [app for _, app in scored]


def refusal_reason(
    argv: list[str], raw_command: str, *, full_exec: bool = False
) -> str | None:
    """Return a plain-English safety refusal if `argv` / `raw_command` crosses a hard workstation boundary.

    When `full_exec=True` (user-level execution permissions), ordinary user shell binaries, git mutations,
    package managers, and shell chains are allowed (subject to approval/auto_approve), while secret/key/wallet
    files and Atlas's clone cache (`~/.kgirl/repos/*`) remain protected.
    """
    # Shared ordering invariant: floors -> full_exec -> guarded-mode rules.
    floor_why = check_action_floors(argv, raw_command)
    if floor_why:
        return floor_why
    if full_exec:
        return None
    prog = Path(argv[0]).name.lower()
    if prog in _ALWAYS_BLOCKED_BINS:
        return f"`{prog}` requires direct manual execution by the user in their own terminal"
    if prog == "rm":
        flags = "".join(
            a[1:] for a in argv[1:] if a.startswith("-") and not a.startswith("--")
        )
        longs = {a for a in argv[1:] if a.startswith("--")}
        if (
            "r" in flags
            or "R" in flags
            or "f" in flags
            or "--recursive" in longs
            or "--force" in longs
        ):
            return "`rm -r` / `rm -f` is blocked; ask the user before deleting files"
    if prog == "kill" and any(a in ("-9", "-KILL", "-SIGKILL") for a in argv[1:]):
        return "`kill -9` is blocked by safety rules"
    if prog == "git" and len(argv) >= 2:
        sub = next((a for a in argv[1:] if not a.startswith("-")), "")
        if sub in (
            "push",
            "commit",
            "merge",
            "rebase",
            "reset",
            "clean",
            "checkout",
            "filter-branch",
        ):
            return f"`git {sub}` requires explicit user control"
    if prog in ("pip", "pip3") and "install" in argv[1:]:
        return "package installation (`pip install`) requires asking the user first"
    return None


def user_exec_enabled() -> bool:
    return os.environ.get("KGIRL_USER_EXEC", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "full",
        "on",
    )


class DesktopController:
    """Safe, audited desktop & workstation execution surface for kgirl."""

    def __init__(
        self,
        *,
        confirm: Confirm | None = None,
        auto_approve: bool = False,
        full_exec: bool | None = None,
        notify_cb: Notify | None = None,
        cwd: str | os.PathLike | None = None,
        app_dirs: list[Path] | None = None,
        run_timeout: float = 120.0,
        policy=None,
    ):
        self.confirm = confirm
        self.auto_approve = auto_approve
        self.full_exec = user_exec_enabled() if full_exec is None else bool(full_exec)
        self.notify_cb = notify_cb or (lambda text: None)
        self.cwd = Path(cwd).expanduser().resolve() if cwd else Path.home().resolve()
        self.policy = policy
        self.app_dirs = app_dirs
        self.run_timeout = run_timeout
        self.allowed: list[list[str]] = []
        self.allowed_shell: set[str] = set()
        self.audit: list[AuditEvent] = []
        self._cold_start_thread: threading.Thread | None = None

    def _audit(self, action: str, target: str, outcome: str) -> None:
        self.audit.append(AuditEvent(len(self.audit) + 1, action, target, outcome))

    def audit_since(self, seq: int = 0) -> list[AuditEvent]:
        return list(self.audit[max(0, int(seq)) :])

    def allowed_commands(self) -> list[list[str]]:
        return list(self.allowed)

    def _resolve_local_path(
        self,
        raw: str | os.PathLike | None,
        *,
        must_exist: bool = False,
        write: bool = False,
    ) -> Path:
        text = str(raw or ".").strip() or "."
        p = Path(text).expanduser()
        resolved = (p if p.is_absolute() else (self.cwd / p)).resolve()
        prot = _protected_path_reason(text) or _protected_path_reason(str(resolved))
        if prot:
            raise WorkspaceError(f"path {text!r} is protected ({prot})")
        if write:
            home = Path.home().resolve()
            if _is_same_or_child(resolved, (home / ".kgirl" / "repos").resolve()):
                raise WorkspaceError(
                    "refusing to write inside ~/.kgirl/repos (Atlas clone cache)"
                )
            if ".git" in resolved.parts:
                raise WorkspaceError(
                    ".git internals cannot be edited directly; use the git tool"
                )
        if must_exist and not resolved.exists():
            raise WorkspaceError(f"{resolved} does not exist")
        return resolved

    def set_cwd(self, path: str | os.PathLike) -> str:
        target = self._resolve_local_path(path, must_exist=True)
        if not target.is_dir():
            raise WorkspaceError(f"{target} is not a directory")
        self.cwd = target
        self._audit("cd", str(target), "ok")
        return f"working directory is now {target}"

    def allow(self, command: str) -> list[str]:
        exact = (command or "").strip()
        argv = shlex.split(exact)
        if not argv:
            raise WorkspaceError("empty command")
        why = refusal_reason(argv, exact, full_exec=self.full_exec)
        if why:
            raise WorkspaceError(f"cannot allow `{exact}`: {why}")
        if has_shell_operator(exact):
            self.allowed_shell.add(exact)
        if argv not in self.allowed:
            self.allowed.append(argv)
        return argv

    def describe(self) -> str:
        perm = "user-exec (full shell permissions)" if self.full_exec else "guarded"
        mode = (
            "auto-approved"
            if self.auto_approve
            else "asks the user's OK on unlisted commands"
        )
        return (
            f"DESKTOP WORKSTATION: active on {self.cwd} ({perm}, {mode}). "
            "You have live local tools to launch desktop apps (`open_app`), control media (`media`), adjust audio "
            "(`volume`), open URLs/folders (`open_url`), send notifications (`notify`), inspect apps/processes/"
            "sessions/hardware (`system_info`), coordinate other AI coding sessions (`sessions`), inspect & run git "
            "(`git`), read/list/edit/write files anywhere non-secret (`ls`, `read_file`, `grep`, `edit`, `write_file`), "
            "switch project directory (`use_workspace`), switch models/weights/quants (`models`), and run commands "
            "with optional `cwd` (`host_run`). NEVER claim you lack machine access — call the tool directly."
        )

    # ------------------------------------------------------------------ 1. Launch GUI / Desktop Apps
    def open_app(self, app_name: str, uri: str | None = None) -> str:
        query = (app_name or "").strip()
        if not query:
            raise WorkspaceError('open_app needs `app`, e.g. {"app": "spotify"}')
        if uri:
            uri = uri.strip()
            if not uri.startswith(_SAFE_URI_SCHEMES):
                prot = _protected_path_reason(uri)
                if prot:
                    raise WorkspaceError(f"refusing protected URI/path ({prot})")

        apps = discover_apps(self.app_dirs)
        matches = match_app(query, apps)
        chosen: DesktopApp | None = matches[0] if matches else None

        if chosen is not None:
            argv = chosen.build_argv(uri)
            if not argv:
                raise WorkspaceError(f"{chosen.name} has an empty Exec entry")
            if chosen.terminal:
                for term in ("alacritty", "konsole", "xterm"):
                    if shutil.which(term):
                        argv = [term, "-e", *argv]
                        break
            label = f"{chosen.name} ({shlex.join(argv)})"
        else:
            if not re.fullmatch(r"[A-Za-z0-9._+-]+", query):
                sample = ", ".join(a.name for a in apps[:12] if not a.no_display)
                raise WorkspaceError(
                    f"no installed desktop application matched {query!r} (examples: {sample})"
                )
            why = refusal_reason([query], query)
            if why:
                raise WorkspaceError(f"refused to launch {query!r}: {why}")
            found_bin = shutil.which(query)
            if not found_bin:
                sample = (
                    ", ".join(a.name for a in match_app(query[:3], apps)[:8]) or "none"
                )
                raise WorkspaceError(
                    f"{query!r} is not installed as a desktop app or binary in PATH (similar: {sample})"
                )
            argv = [found_bin, *([uri] if uri else [])]
            label = shlex.join(argv)

        why = refusal_reason(argv, shlex.join(argv))
        if why:
            raise WorkspaceError(f"refused to launch {label}: {why}")

        env = desktop_env()
        self.notify_cb(f"launching {label}")
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(Path.home()),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                start_new_session=True,
                text=True,
            )
        except OSError as exc:
            self._audit("open_app", query, f"failed: {type(exc).__name__}")
            raise WorkspaceError(f"could not start {label}: {exc}") from exc

        time.sleep(0.15)
        rc = proc.poll()
        err_tail = ""
        if proc.stderr is not None:
            if rc is not None:
                try:
                    err_tail = (proc.stderr.read() or "").strip()[:300]
                except OSError:
                    err_tail = ""
            proc.stderr.close()

        if rc is not None and rc != 0:
            self._audit("open_app", query, f"exit={rc}")
            raise WorkspaceError(
                f"{label} exited immediately with code {rc}"
                + (f": {err_tail}" if err_tail else "")
            )

        outcome = (
            f"launched pid={proc.pid}"
            if rc is None
            else f"launched (forked exit=0, pid={proc.pid})"
        )
        self._audit("open_app", query, outcome)
        return f"launched {label} ({outcome})"

    # ------------------------------------------------------------------ 2. MPRIS2 Media & Spotify Control
    def _mpris_players(self) -> list[str]:
        if not shutil.which("dbus-send"):
            return []
        try:
            proc = subprocess.run(
                [
                    "dbus-send",
                    "--session",
                    "--dest=org.freedesktop.DBus",
                    "--type=method_call",
                    "--print-reply",
                    "/org/freedesktop/DBus",
                    "org.freedesktop.DBus.ListNames",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                env=desktop_env(),
            )
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode != 0:
            return []
        found = re.findall(r'"(org\.mpris\.MediaPlayer2\.[^"]+)"', proc.stdout or "")
        return sorted(set(found), key=lambda s: (0 if "spotify" in s.lower() else 1, s))

    def _pick_mpris(self, player: str | None) -> str | None:
        players = self._mpris_players()
        if not players:
            return None
        if player:
            want = player.strip().lower()
            for p in players:
                if want in p.lower():
                    return p
            return None
        return players[0]

    def _play_when_ready(
        self, act: str, *, tries: int = 60, poll_s: float = 0.5
    ) -> threading.Thread:
        method = {
            "play": "Play",
            "toggle": "PlayPause",
            "play-pause": "PlayPause",
            "playpause": "PlayPause",
        }[act]

        def wait_and_play() -> None:
            for _ in range(tries):
                time.sleep(poll_s)
                dest = self._pick_mpris("spotify")
                if dest is None:
                    continue
                try:
                    subprocess.run(
                        [
                            "dbus-send",
                            "--session",
                            f"--dest={dest}",
                            "--type=method_call",
                            "/org/mpris/MediaPlayer2",
                            f"org.mpris.MediaPlayer2.Player.{method}",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=3.0,
                        env=desktop_env(),
                    )
                    self._audit(
                        "media", f"spotify:cold_start_{act}", f"{method} executed"
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    self._audit(
                        "media",
                        f"spotify:cold_start_{act}",
                        f"failed: {type(exc).__name__}",
                    )
                return
            self._audit(
                "media", f"spotify:cold_start_{act}", "gave up waiting for MPRIS"
            )

        t = threading.Thread(
            target=wait_and_play, daemon=True, name="spotify-cold-start-play"
        )
        t.start()
        return t

    def media(
        self, action: str = "status", player: str | None = None, uri: str | None = None
    ) -> str:
        act = (action or "status").strip().lower()
        valid = {
            "status",
            "play",
            "pause",
            "toggle",
            "play-pause",
            "playpause",
            "next",
            "previous",
            "prev",
            "stop",
            "open_uri",
        }
        if act not in valid:
            raise WorkspaceError(
                f"unknown media action {act!r}; choose play, pause, toggle, next, previous, stop, status, or open_uri"
            )

        dest = self._pick_mpris(player)
        if dest is None and act in (
            "play",
            "toggle",
            "play-pause",
            "playpause",
            "open_uri",
        ):
            if (player or "spotify").lower() in ("spotify", ""):
                if match_app("spotify", discover_apps(self.app_dirs)):
                    launch_msg = self.open_app(
                        "spotify", uri=uri if act == "open_uri" else None
                    )
                    for _ in range(12):
                        time.sleep(0.25)
                        dest = self._pick_mpris("spotify")
                        if dest:
                            break
                    if dest is None or act == "open_uri":
                        if dest is None and act != "open_uri":
                            self._cold_start_thread = self._play_when_ready(act)
                            return f"{launch_msg} (Spotify is starting up; {act} will fire automatically when ready)"
                        return f"{launch_msg} (Spotify is starting up)"

        if dest is None:
            active = (
                ", ".join(
                    p.removeprefix("org.mpris.MediaPlayer2.")
                    for p in self._mpris_players()
                )
                or "none"
            )
            return f'no active media player matched (running MPRIS players: {active}). Use open_app {{"app": "spotify"}} to launch one.'

        short = dest.removeprefix("org.mpris.MediaPlayer2.")
        env = desktop_env()

        if act == "status":
            status_out = subprocess.run(
                [
                    "dbus-send",
                    "--session",
                    f"--dest={dest}",
                    "--type=method_call",
                    "--print-reply",
                    "/org/mpris/MediaPlayer2",
                    "org.freedesktop.DBus.Properties.Get",
                    "string:org.mpris.MediaPlayer2.Player",
                    "string:PlaybackStatus",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                env=env,
            )
            meta_out = subprocess.run(
                [
                    "dbus-send",
                    "--session",
                    f"--dest={dest}",
                    "--type=method_call",
                    "--print-reply",
                    "/org/mpris/MediaPlayer2",
                    "org.freedesktop.DBus.Properties.Get",
                    "string:org.mpris.MediaPlayer2.Player",
                    "string:Metadata",
                ],
                capture_output=True,
                text=True,
                timeout=3.0,
                env=env,
            )
            state_m = re.search(
                r'variant\s+string\s+"([^"]+)"', status_out.stdout or ""
            )
            state = state_m.group(1) if state_m else "unknown"
            raw_meta = meta_out.stdout or ""
            title_m = re.search(
                r'"xesam:title"\s+variant\s+string\s+"([^"]*)"', raw_meta
            )
            artist_m = re.search(
                r'"xesam:artist"\s+variant\s+array\s*\[\s*string\s+"([^"]*)"', raw_meta
            )
            track = title_m.group(1) if title_m else "(unknown track)"
            artist = artist_m.group(1) if artist_m else ""
            summary = f"{short}: {state} — {track}" + (
                f" by {artist}" if artist else ""
            )
            self._audit("media", f"{short}:status", state)
            return summary

        method_map = {
            "play": "Play",
            "pause": "Pause",
            "toggle": "PlayPause",
            "play-pause": "PlayPause",
            "playpause": "PlayPause",
            "next": "Next",
            "previous": "Previous",
            "prev": "Previous",
            "stop": "Stop",
            "open_uri": "OpenUri",
        }
        method = method_map[act]
        cmd = [
            "dbus-send",
            "--session",
            f"--dest={dest}",
            "--type=method_call",
            "--print-reply",
            "/org/mpris/MediaPlayer2",
            f"org.mpris.MediaPlayer2.Player.{method}",
        ]
        if method == "OpenUri":
            if not uri:
                raise WorkspaceError(
                    "media action='open_uri' requires `uri` (e.g. 'spotify:track:...')"
                )
            cmd.append(f"string:{uri}")

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=4.0, env=env)
        if proc.returncode != 0:
            self._audit("media", f"{short}:{act}", "error")
            raise WorkspaceError(
                f"MPRIS {method} on {short} failed: {(proc.stderr or '').strip()[:200]}"
            )
        self._audit("media", f"{short}:{act}", "ok")
        return f"{short}: {method} executed"

    # ------------------------------------------------------------------ 3. System Volume Control
    def volume(self, action: str = "status", level: int | float | None = None) -> str:
        act = (action or "status").strip().lower()
        env = desktop_env()
        if shutil.which("wpctl"):
            if act == "status":
                r = subprocess.run(
                    ["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"],
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                    env=env,
                )
                out = (r.stdout or r.stderr or "").strip()
                m = re.search(r"Volume:\s*([0-9]+(?:\.[0-9]+)?)", out)
                if m:
                    pct = int(round(float(m.group(1)) * 100))
                    muted = " [MUTED]" if "MUTED" in out.upper() else ""
                    out = f"Volume: {pct}%{muted}"
                self._audit("volume", "status", out or f"exit={r.returncode}")
                return out or "could not read PipeWire volume"
            if act == "set":
                if level is None:
                    raise WorkspaceError("volume action='set' requires `level` (0–150)")
                pct = max(0, min(150, int(round(float(level)))))
                subprocess.run(
                    [
                        "wpctl",
                        "set-volume",
                        "-l",
                        "1.5",
                        "@DEFAULT_AUDIO_SINK@",
                        f"{pct}%",
                    ],
                    check=False,
                    timeout=3.0,
                    env=env,
                )
                subprocess.run(
                    ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"],
                    check=False,
                    timeout=3.0,
                    env=env,
                )
                self._audit("volume", f"set:{pct}%", "ok")
                return self.volume("status")
            if act in ("up", "down"):
                step = max(
                    1, min(50, int(round(float(level))) if level is not None else 5)
                )
                sign = "+" if act == "up" else "-"
                subprocess.run(
                    [
                        "wpctl",
                        "set-volume",
                        "-l",
                        "1.5",
                        "@DEFAULT_AUDIO_SINK@",
                        f"{step}%{sign}",
                    ],
                    check=False,
                    timeout=3.0,
                    env=env,
                )
                self._audit("volume", f"{act}:{step}%", "ok")
                return self.volume("status")
            if act in ("mute", "unmute", "toggle_mute", "toggle"):
                arg = {
                    "mute": "1",
                    "unmute": "0",
                    "toggle_mute": "toggle",
                    "toggle": "toggle",
                }[act]
                subprocess.run(
                    ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", arg],
                    check=False,
                    timeout=3.0,
                    env=env,
                )
                self._audit("volume", act, "ok")
                return self.volume("status")
            raise WorkspaceError(
                f"unknown volume action {act!r}; choose status, set, up, down, mute, unmute, or toggle_mute"
            )

        if shutil.which("pactl"):
            if act == "set" and level is not None:
                pct = max(0, min(150, int(round(float(level)))))
                subprocess.run(
                    ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{pct}%"],
                    check=False,
                    timeout=3.0,
                    env=env,
                )
                self._audit("volume", f"set:{pct}%", "ok")
                return f"volume set to {pct}% via pactl"
            if act in ("mute", "unmute", "toggle_mute", "toggle"):
                arg = {
                    "mute": "1",
                    "unmute": "0",
                    "toggle_mute": "toggle",
                    "toggle": "toggle",
                }[act]
                subprocess.run(
                    ["pactl", "set-sink-mute", "@DEFAULT_SINK@", arg],
                    check=False,
                    timeout=3.0,
                    env=env,
                )
                self._audit("volume", act, "ok")
                return f"mute={arg} via pactl"
            r = subprocess.run(
                ["pactl", "get-sink-volume", "@DEFAULT_SINK@"],
                capture_output=True,
                text=True,
                timeout=3.0,
                env=env,
            )
            return (r.stdout or "").strip() or "pactl volume read"
        raise WorkspaceError("neither wpctl nor pactl is installed")

    # ------------------------------------------------------------------ 4. Open URL / Folder / File
    def open_url(self, target: str) -> str:
        raw = (target or "").strip()
        if not raw:
            raise WorkspaceError(
                "open_url needs `target` (a URL, spotify:... URI, or local folder/file)"
            )
        if not raw.startswith(_SAFE_URI_SCHEMES):
            prot = _protected_path_reason(raw)
            if prot:
                raise WorkspaceError(f"refusing to open protected path ({prot})")
            p = Path(raw).expanduser().resolve()
            if not p.exists():
                raise WorkspaceError(f"{p} does not exist")
            shown = str(p)
        else:
            shown = raw

        opener = shutil.which("xdg-open") or shutil.which("gio")
        if not opener:
            raise WorkspaceError("xdg-open is not installed")
        argv = (
            [opener, shown]
            if Path(opener).name == "xdg-open"
            else [opener, "open", shown]
        )
        self.notify_cb(f"opening {shown}")
        proc = subprocess.Popen(
            argv,
            cwd=str(Path.home()),
            env=desktop_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._audit("open_url", shown, f"pid={proc.pid}")
        return f"opened {shown} (pid={proc.pid})"

    # ------------------------------------------------------------------ 5. Desktop Notification
    def notify(self, title: str, body: str = "") -> str:
        t = (title or "").strip()[:120]
        b = (body or "").strip()[:400]
        if not t:
            raise WorkspaceError("notify needs `title`")
        if not shutil.which("notify-send"):
            raise WorkspaceError("notify-send is not installed")
        argv = ["notify-send", "-a", "kgirl", t, *([b] if b else [])]
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=3.0, env=desktop_env()
        )
        if proc.returncode != 0:
            raise WorkspaceError(
                f"notify-send failed: {(proc.stderr or '').strip()[:200]}"
            )
        self._audit("notify", t, "sent")
        return f"sent desktop notification: {t}"

    # ------------------------------------------------------------------ 6. Workstation System Info
    def system_info(self, what: str = "summary", query: str = "") -> str:
        kind = (what or "summary").strip().lower()
        q = (query or "").strip().lower()
        env = desktop_env()

        if kind == "apps":
            apps = match_app(q, discover_apps(self.app_dirs))
            visible = [a for a in apps if not a.no_display or q][:40]
            if not visible:
                return f"no installed desktop apps matched {q!r}"
            return "\n".join(
                f"{a.desktop_id:<36} {a.name}"
                + (f" — {a.generic_name}" if a.generic_name else "")
                for a in visible
            )

        if kind == "processes":
            r = subprocess.run(
                [
                    "ps",
                    "-u",
                    str(os.getuid()),
                    "-o",
                    "pid,pcpu,pmem,comm,args",
                    "--sort=-pcpu",
                ],
                capture_output=True,
                text=True,
                timeout=4.0,
                env=env,
            )
            lines = (r.stdout or "").splitlines()
            if q and lines:
                head, rest = lines[0], [ln for ln in lines[1:] if q in ln.lower()]
                lines = [head, *rest[:35]]
            else:
                lines = lines[:30]
            return "\n".join(ln[:140] for ln in lines) or "no matching processes"

        if kind == "disk":
            r = subprocess.run(
                ["df", "-h", str(Path.home())],
                capture_output=True,
                text=True,
                timeout=4.0,
                env=env,
            )
            return (r.stdout or "").strip()

        if kind == "audio":
            players = [
                p.removeprefix("org.mpris.MediaPlayer2.") for p in self._mpris_players()
            ]
            vol = (
                self.volume("status")
                if (shutil.which("wpctl") or shutil.which("pactl"))
                else "unavailable"
            )
            return f"volume: {vol}\nmpris players: {', '.join(players) or 'none'}"

        if kind == "sessions":
            return self.sessions("list", project=query or None)

        if kind == "gpu":
            if not shutil.which("nvidia-smi"):
                return "nvidia-smi not found"
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,temperature.gpu,utilization.gpu,memory.used,memory.total",
                    "--format=csv",
                ],
                capture_output=True,
                text=True,
                timeout=4.0,
                env=env,
            )
            return (r.stdout or "").strip()

        parts: list[str] = []
        for cmd in (["uname", "-srn"], ["uptime", "-p"], ["free", "-h"]):
            if shutil.which(cmd[0]):
                r = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=3.0, env=env
                )
                if r.stdout:
                    parts.append(r.stdout.strip())
        players = [
            p.removeprefix("org.mpris.MediaPlayer2.") for p in self._mpris_players()
        ]
        parts.append(f"active media players: {', '.join(players) or 'none'}")
        return "\n".join(parts)

    # ------------------------------------------------------------------ 7. Guarded Workstation Command Execution
    def host_run(
        self,
        command: str,
        background: bool = False,
        cwd: str | os.PathLike | None = None,
    ) -> str:
        exact = (command or "").strip()
        if not exact:
            raise WorkspaceError("host_run needs `command`")
        try:
            argv = shlex.split(exact)
        except ValueError as exc:
            raise WorkspaceError(f"cannot parse command: {exc}") from exc
        if not argv:
            raise WorkspaceError("host_run needs `command`")

        run_cwd = self._resolve_local_path(cwd, must_exist=True) if cwd else self.cwd
        if not run_cwd.is_dir():
            raise WorkspaceError(f"cwd {run_cwd} is not a directory")

        why = check_action_floors(argv, exact, root=run_cwd) or refusal_reason(argv, exact, full_exec=self.full_exec)
        if why:
            self._audit("host_run", "[blocked]", f"refused: {why}")
            raise WorkspaceError(f"command refused: {why}")

        shell = has_shell_operator(exact)
        if shell and not (
            self.full_exec
            or self.auto_approve
            or exact in self.allowed_shell
            or self.confirm is not None
        ):
            self._audit("host_run", exact, "refused: shell operator")
            raise WorkspaceError(
                "commands with shell operators (`|`, `&&`, `;`, `>`) require `--full-exec`, `/exec full`, "
                "`--yes`, interactive approval, or explicit `/allow`; or pass `cwd` with a single command."
            )

        shown = exact if shell else shlex.join(argv)
        preapproved = self.auto_approve or (
            exact in self.allowed_shell if shell else argv in self.allowed
        )
        if not preapproved:
            if self.confirm is None:
                self._audit("host_run", shown, "refused: needs user approval")
                raise WorkspaceError(
                    f"`{shown}` needs the user's approval (start with `--yes`, toggle `/auto on`, or `/allow {shown}`)."
                )
            if not self.confirm(f"run on this machine ({run_cwd})?", "$ " + shown):
                self._audit("host_run", shown, "declined by user")
                raise WorkspaceError("the user declined to run that command")

        env = desktop_env()
        self.notify_cb(
            f"$ {shown}  [{run_cwd}]" + ("  [background]" if background else "")
        )
        if background:
            try:
                proc = subprocess.Popen(
                    exact if shell else argv,
                    cwd=str(run_cwd),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    shell=shell,
                )
            except OSError as exc:
                self._audit("host_run", shown, f"could not start: {type(exc).__name__}")
                raise WorkspaceError(f"could not start `{shown}`: {exc}") from exc
            self._audit("host_run", shown, f"background pid={proc.pid}")
            return f"$ {shown}\nstarted in background (pid={proc.pid})"

        try:
            proc = subprocess.run(
                exact if shell else argv,
                cwd=str(run_cwd),
                capture_output=True,
                text=True,
                timeout=self.run_timeout,
                env=env,
                stdin=subprocess.DEVNULL,
                shell=shell,
            )
        except subprocess.TimeoutExpired:
            self._audit("host_run", shown, f"timeout after {self.run_timeout:g}s")
            return (
                f"$ {shown}\ntimed out after {self.run_timeout:g}s "
                '(if this is a GUI or long-running program, use `open_app` or `host_run` with `"background": true`)'
            )
        except OSError as exc:
            self._audit("host_run", shown, f"could not start: {type(exc).__name__}")
            return f"$ {shown}\ncould not start: {exc}"

        out = (proc.stdout or "") + (proc.stderr or "")
        if len(out) > RUN_OUTPUT:
            out = (
                f"…(output truncated; showing last {RUN_OUTPUT} characters)\n"
                + out[-RUN_OUTPUT:]
            )
        self._audit("host_run", shown, f"exit={proc.returncode}")
        return f"$ {shown}  (in {run_cwd})\nexit={proc.returncode}\n{out}".rstrip()

    # ------------------------------------------------------------------ 8. Local File & Directory Management
    def fs_ls(self, path: str = ".", depth: int = 1, limit: int = 200) -> str:
        base = self._resolve_local_path(path, must_exist=True)
        if base.is_file():
            return f"{base}  ({base.stat().st_size} B)"
        depth = max(1, min(3, int(depth)))
        lines: list[str] = []
        truncated = False

        def walk(directory: Path, level: int) -> None:
            nonlocal truncated
            try:
                entries = sorted(
                    directory.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower())
                )
            except OSError:
                return
            for entry in entries:
                if entry.name == ".git" or _protected_path_reason(str(entry)):
                    continue
                if len(lines) >= limit:
                    truncated = True
                    return
                rel = entry.relative_to(base).as_posix()
                if entry.is_dir() and not entry.is_symlink():
                    lines.append(f"{rel}/")
                    if level < depth and entry.name not in (
                        "node_modules",
                        "__pycache__",
                        ".venv",
                        "venv",
                    ):
                        walk(entry, level + 1)
                else:
                    try:
                        sz = entry.stat().st_size
                    except OSError:
                        sz = 0
                    lines.append(f"{rel}  ({sz} B)")

        walk(base, 1)
        if truncated:
            lines.append(f"…(truncated at {limit} entries)")
        self._audit("ls", str(base), f"{len(lines)} entries")
        return f"[{base}]\n" + ("\n".join(lines) or "(empty)")

    def fs_read(self, path: str, start: int = 1, end: int | None = None) -> str:
        target = self._resolve_local_path(path, must_exist=True)
        if target.is_dir():
            return self.fs_ls(str(target), depth=1)
        raw = target.read_bytes()
        if b"\x00" in raw[:4096]:
            raise WorkspaceError(f"{target.name} is binary")
        text = raw.decode("utf-8", errors="replace")
        why = secret_reason(str(target), text)
        if why:
            raise WorkspaceError(f"{target} looks like it holds a secret ({why})")
        lines = text.splitlines()
        lo = max(1, int(start or 1))
        hi = min(len(lines), int(end) if end else lo + READ_LINES - 1)
        body = "\n".join(f"{i:4d} {lines[i - 1]}" for i in range(lo, hi + 1))
        if len(body) > LOOK_OUTPUT:
            body = body[:LOOK_OUTPUT] + "\n…(truncated)"
        return f"{target}: lines {lo}-{hi} of {len(lines)}\n{body}"

    def fs_grep(self, pattern: str, path: str = ".", limit: int = 80) -> str:
        base = self._resolve_local_path(path, must_exist=True)
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            raise WorkspaceError(f"invalid regex {pattern!r}: {exc}") from exc
        hits: list[str] = []
        files = [base] if base.is_file() else []
        if base.is_dir():
            for dp, dns, fns in os.walk(base):
                dns[:] = sorted(
                    d
                    for d in dns
                    if d not in (".git", "node_modules", "__pycache__", ".venv", "venv")
                )
                for fn in sorted(fns):
                    fp = Path(dp) / fn
                    if not fp.is_symlink() and not _protected_path_reason(str(fp)):
                        files.append(fp)
                    if len(files) >= 1500:
                        break
                if len(files) >= 1500:
                    break
        for fp in files:
            try:
                if fp.stat().st_size > 256 * 1024:
                    continue
                raw = fp.read_bytes()
                if b"\x00" in raw[:2048]:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue
            if secret_reason(str(fp), text):
                continue
            rel = fp.relative_to(base).as_posix() if base.is_dir() else fp.name
            for lineno, line in enumerate(text.splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:180]}")
                    if len(hits) >= limit:
                        return "\n".join(hits) + f"\n…(stopped at {limit} hits)"
        return "\n".join(hits) or f"no matches for {pattern!r} under {base}"

    def fs_write(self, path: str, content: str) -> str:
        target = self._resolve_local_path(path, write=True)
        data = content.encode("utf-8")
        if len(data) > WRITE_BYTES:
            raise WorkspaceError(f"refusing to write more than {WRITE_BYTES} bytes")
        why = secret_reason(str(target), content)
        if why:
            raise WorkspaceError(
                f"refusing to write content that looks like a secret ({why})"
            )
        if not self.auto_approve:
            if self.confirm is None:
                raise WorkspaceError(
                    f"writing {target} requires user approval (--yes or /auto on)"
                )
            if not self.confirm(
                f"write {target} ({len(data)} bytes)?", f"write {target}"
            ):
                raise WorkspaceError("the user declined to write that file")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self._audit("write_file", str(target), f"{len(data)} B")
        return f"wrote {target} ({len(data)} bytes)"

    def fs_edit(self, path: str, search: str, replace: str) -> str:
        target = self._resolve_local_path(path, must_exist=True, write=True)
        before = target.read_text(encoding="utf-8")
        why = secret_reason(str(target), before)
        if why:
            raise WorkspaceError(f"{target} looks like it holds a secret ({why})")
        if not search:
            raise WorkspaceError("edit needs non-empty `search` text")
        if before.count(search) == 1:
            after = before.replace(search, replace, 1)
        elif before.count(search) > 1:
            raise WorkspaceError(
                "`search` matched multiple places; include more surrounding lines"
            )
        else:
            after = _loose_replace(before, search, replace)
            if after is None:
                raise WorkspaceError(f"`search` text was not found in {target}")
        if not self.auto_approve:
            if self.confirm is None:
                raise WorkspaceError(
                    f"editing {target} requires user approval (--yes or /auto on)"
                )
            if not self.confirm(f"edit {target}?", f"edit {target}"):
                raise WorkspaceError("the user declined to edit that file")
        target.write_text(after, encoding="utf-8")
        self._audit("edit", str(target), "applied")
        return f"edited {target}"

    # ------------------------------------------------------------------ 9. Version Control (Git)
    @staticmethod
    def _is_readonly_git(sub: str, extra: list[str]) -> bool:
        if sub == "branch":
            solo = {
                "-v",
                "-vv",
                "-a",
                "--all",
                "-r",
                "--remotes",
                "-l",
                "--list",
                "--show-current",
                "-q",
                "--quiet",
                "-i",
                "--ignore-case",
                "--no-color",
                "--no-column",
                "--no-abbrev",
                "--column",
            }
            valued = (
                "--sort",
                "--format",
                "--color",
                "--abbrev",
                "--column",
                "--merged",
                "--no-merged",
                "--contains",
                "--no-contains",
                "--points-at",
            )
            optional_val = {
                "--merged",
                "--no-merged",
                "--contains",
                "--no-contains",
                "--points-at",
            }
            requires_val = {"--sort", "--format", "--color", "--abbrev"}
            i = 0
            while i < len(extra):
                tok = extra[i]
                if tok in solo:
                    i += 1
                    continue
                if any(tok.startswith(flag + "=") for flag in valued):
                    i += 1
                    continue
                if tok in requires_val:
                    if i + 1 >= len(extra) or extra[i + 1].startswith("-"):
                        return False
                    i += 2
                    continue
                if tok in optional_val:
                    if i + 1 < len(extra) and not extra[i + 1].startswith("-"):
                        i += 2
                    else:
                        i += 1
                    continue
                return False
            return True
        if sub == "worktree":
            if not extra:
                return True
            if extra[0] != "list":
                return False
            allowed = {"--porcelain", "-v", "--verbose", "-z"}
            return all(
                tok in allowed or tok.startswith("--expire=") for tok in extra[1:]
            )
        for tok in extra:
            if tok in {"--ext-diff", "--textconv", "--output", "-o"} or tok.startswith(
                "--output="
            ):
                return False
        return True

    def git_op(
        self,
        action: str = "status",
        path: str | os.PathLike | None = None,
        args: str | list[str] = "",
    ) -> str:
        sub = (action or "status").strip().lower()
        repo_dir = self._resolve_local_path(path, must_exist=True) if path else self.cwd
        if repo_dir.is_file():
            repo_dir = repo_dir.parent
        extra = shlex.split(args) if isinstance(args, str) else [str(a) for a in args]
        readonly_map: dict[str, list[str]] = {
            "status": ["git", "status", "-sb", *extra],
            "diff": ["git", "diff", *extra],
            "log": ["git", "log", *(extra or ["--oneline", "-n", "15"])],
            "branch": ["git", "branch", *(extra or ["-vv"])],
            "worktree": ["git", "worktree", *(extra or ["list"])],
            "show": ["git", "show", *(extra or ["--stat", "HEAD"])],
        }
        if sub in readonly_map and self._is_readonly_git(sub, extra):
            cmd = readonly_map[sub]
            r = subprocess.run(
                cmd,
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=30.0,
                env=desktop_env(),
            )
            out = (r.stdout or "") + (r.stderr or "")
            if len(out) > RUN_OUTPUT:
                out = (
                    f"…(output truncated; showing last {RUN_OUTPUT} chars)\n"
                    + out[-RUN_OUTPUT:]
                )
            self._audit("git", f"{sub}@{repo_dir.name}", f"exit={r.returncode}")
            return f"$ {shlex.join(cmd)}  (in {repo_dir})\nexit={r.returncode}\n{out}".rstrip()

        cmd = ["git", sub, *extra]
        return self.host_run(shlex.join(cmd), cwd=repo_dir)

    # ------------------------------------------------------------------ 10. Multi-Session Coordination (Porter)
    def sessions(
        self,
        action: str = "list",
        *,
        project: str | None = None,
        to: str | None = None,
        message: str | None = None,
        kind: str = "progress",
        db_path: Path | None = None,
    ) -> str:
        act = (action or "list").strip().lower()
        porter_db = db_path or _porter_db_path()

        if act == "scan":
            lines = [
                self.sessions("list", project=project, db_path=porter_db),
                "",
                "GIT REPO STATUS:",
            ]
            candidates: list[Path] = []
            if project:
                p = Path(project).expanduser()
                if p.exists():
                    candidates.append(p.resolve())
            else:
                home = Path.home().resolve()
                for base in (self.cwd, home / "work", home):
                    if not base.is_dir():
                        continue
                    if (base / ".git").exists():
                        candidates.append(base)
                    else:
                        for child in sorted(base.iterdir()):
                            if (
                                child.is_dir()
                                and not child.name.startswith(".")
                                and (child / ".git").exists()
                            ):
                                candidates.append(child)
            seen: set[Path] = set()
            for repo in candidates[:25]:
                if repo in seen:
                    continue
                seen.add(repo)
                r = subprocess.run(
                    ["git", "status", "-sb"],
                    cwd=str(repo),
                    capture_output=True,
                    text=True,
                    timeout=5.0,
                )
                st = (r.stdout or "").strip().splitlines()
                branch = st[0] if st else "(unknown)"
                dirty = len(st) - 1 if len(st) > 1 else 0
                lines.append(
                    f"  {str(repo):<48} {branch}  ({dirty} modified/untracked)"
                )
            return "\n".join(lines)

        if not porter_db.is_file():
            return f"Porter ledger not found at {porter_db}; no shared multi-agent session records yet."

        if act in ("message", "send", "msg"):
            recipient = (to or "").strip()
            body = (message or "").strip()
            if not recipient or not body:
                raise WorkspaceError(
                    "sessions action='message' requires `to` (session id) and `message`"
                )
            proj = (project or str(self.cwd)).strip()
            now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            conn = sqlite3.connect(str(porter_db), timeout=3.0)
            try:
                cur = conn.execute(
                    "INSERT INTO events (project, actor, kind, message, paths, recipient, created) "
                    "VALUES (?, ?, 'message', ?, '[]', ?, ?)",
                    (proj, "kgirl-operator", body[:4000], recipient, now_iso),
                )
                conn.commit()
                eid = cur.lastrowid
            except sqlite3.Error as exc:
                self._audit(
                    "sessions",
                    f"message->{recipient}",
                    f"ledger unavailable: {type(exc).__name__}",
                )
                raise WorkspaceError(
                    f"could not send Porter message ({type(exc).__name__})"
                ) from exc
            finally:
                conn.close()
            self._audit("sessions", f"message->{recipient}", f"event#{eid}")
            return f"sent Porter message #{eid} to {recipient} (project={proj})"

        if act == "note":
            body = (message or "").strip()
            if not body:
                raise WorkspaceError("sessions action='note' requires `message`")
            note_kind = (
                kind
                if kind
                in ("progress", "decision", "finding", "blocker", "test", "handoff")
                else "progress"
            )
            proj = (project or str(self.cwd)).strip()
            now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
            conn = sqlite3.connect(str(porter_db), timeout=3.0)
            try:
                cur = conn.execute(
                    "INSERT INTO events (project, actor, kind, message, paths, created) "
                    "VALUES (?, ?, ?, ?, '[]', ?)",
                    (proj, "kgirl-operator", note_kind, body[:4000], now_iso),
                )
                conn.commit()
                eid = cur.lastrowid
            except sqlite3.Error as exc:
                self._audit(
                    "sessions",
                    f"note:{note_kind}",
                    f"ledger unavailable: {type(exc).__name__}",
                )
                raise WorkspaceError(
                    f"could not record Porter note ({type(exc).__name__})"
                ) from exc
            finally:
                conn.close()
            self._audit("sessions", f"note:{note_kind}", f"event#{eid}")
            return f"recorded Porter {note_kind} note #{eid} (project={proj})"

        # Default: list active & recent sessions, claims, and recent notes
        host = socket.gethostname()
        now = datetime.now(timezone.utc)
        try:
            conn = sqlite3.connect(f"file:{porter_db}?mode=ro", uri=True, timeout=2.0)
            conn.row_factory = sqlite3.Row
            try:
                sess_rows = conn.execute(
                    "SELECT id, agent, project, task, host, pid, last_seen, ended, summary "
                    "FROM sessions ORDER BY last_seen DESC LIMIT 30"
                ).fetchall()
                claim_rows = conn.execute(
                    "SELECT session, project, path, intent FROM claims"
                ).fetchall()
                note_rows = conn.execute(
                    "SELECT id, project, actor, kind, message, recipient, created "
                    "FROM events ORDER BY id DESC LIMIT 12"
                ).fetchall()
            finally:
                conn.close()
        except sqlite3.Error as exc:
            self._audit("sessions", "list", f"ledger unavailable: {type(exc).__name__}")
            return f"Porter ledger could not be read ({type(exc).__name__}); no session status is available."

        claims_by_sess: dict[str, list[str]] = {}
        for c in claim_rows:
            claims_by_sess.setdefault(c["session"], []).append(c["path"])

        active_lines: list[str] = []
        recent_lines: list[str] = []
        for s in sess_rows:
            if project and project.lower() not in (s["project"] or "").lower():
                continue
            alive = _session_alive(s, now, host)
            claimed = claims_by_sess.get(s["id"], [])
            claim_txt = f"  claims=[{', '.join(claimed[:4])}]" if claimed else ""
            line = f"  {s['id']:<24} ({s['agent']})  proj={s['project']}  task={(s['task'] or '')[:90]}{claim_txt}"
            if alive:
                active_lines.append(line)
            else:
                recent_lines.append(line)

        out_lines = ["ACTIVE AI SESSIONS (Porter):"]
        out_lines.extend(active_lines or ["  (none active)"])
        out_lines.append("")
        out_lines.append("RECENT SESSIONS:")
        out_lines.extend(recent_lines[:8] or ["  (none)"])
        if note_rows:
            out_lines.append("")
            out_lines.append("RECENT PORTER NOTES / MESSAGES:")
            for n in note_rows[:8]:
                if project and project.lower() not in (n["project"] or "").lower():
                    continue
                to_txt = f" -> {n['recipient']}" if n["recipient"] else ""
                msg = " ".join((n["message"] or "").split())[:140]
                out_lines.append(
                    f"  #{n['id']} [{n['kind']}] {n['actor']}{to_txt}: {msg}"
                )
        return "\n".join(out_lines)
