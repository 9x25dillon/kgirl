"""Offline unit tests for DesktopController, Mind desktop tools, CLI workstation verbs, and MCP kgirl_desktop.

All subprocess calls (`Popen`, `run`) are mocked so tests never launch GUI apps, touch D-Bus/PipeWire,
or modify user state.
"""

from __future__ import annotations

import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness import cli_mind
from kgirl.harness.mcp_server import MCPServer
from kgirl.harness.mind.desktop import (
    DesktopController,
    desktop_env,
    discover_apps,
    match_app,
    parse_desktop_file,
    refusal_reason,
)
from kgirl.harness.mind.workspace import WorkspaceError
from tests.harness.mind import test_mind as base

SPOTIFY_DESKTOP = """[Desktop Entry]
Type=Application
Name=Spotify (Launcher)
GenericName=Music Player
Icon=spotify-launcher
TryExec=spotify-launcher
Exec=spotify-launcher %U
Terminal=false
Categories=Audio;Music;Player;AudioVideo;
StartupWMClass=spotify
"""

FIREFOX_DESKTOP = """[Desktop Entry]
Type=Application
Name=Firefox Web Browser
GenericName=Web Browser
Exec=/usr/lib/firefox/firefox %u
Terminal=false
Categories=Network;WebBrowser;
"""

HIDDEN_DESKTOP = """[Desktop Entry]
Type=Application
Name=Hidden Helper
Exec=helper-bin
Hidden=true
"""


def setUpModule():
    """Put a stand-in spotify-launcher on PATH, so these tests don't depend on what is installed."""
    tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    launcher = Path(tmp.name) / "spotify-launcher"
    launcher.write_text("#!/bin/sh\n", encoding="utf-8")
    launcher.chmod(0o755)
    patch = mock.patch.dict(os.environ, {"PATH": f"{tmp.name}{os.pathsep}{os.environ.get('PATH', '')}"})
    patch.start()
    unittest.addModuleCleanup(patch.stop)


def _write_apps(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "spotify-launcher.desktop").write_text(SPOTIFY_DESKTOP, encoding="utf-8")
    (folder / "firefox.desktop").write_text(FIREFOX_DESKTOP, encoding="utf-8")
    (folder / "hidden.desktop").write_text(HIDDEN_DESKTOP, encoding="utf-8")
    return folder


class DesktopDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.apps_dir = _write_apps(Path(self.tmp.name) / "applications")

    def test_parse_and_discover_skips_hidden_entries(self):
        apps = discover_apps([self.apps_dir])
        ids = [a.desktop_id for a in apps]
        self.assertEqual(ids, ["firefox", "spotify-launcher"])
        self.assertIsNone(parse_desktop_file(self.apps_dir / "hidden.desktop"))

    def test_spotify_query_matches_spotify_launcher_and_strips_field_codes(self):
        apps = discover_apps([self.apps_dir])
        hits = match_app("spotify", apps)
        self.assertTrue(hits)
        top = hits[0]
        self.assertEqual(top.desktop_id, "spotify-launcher")
        self.assertEqual(top.build_argv(), ["spotify-launcher"])
        self.assertEqual(
            top.build_argv("spotify:track:42"), ["spotify-launcher", "spotify:track:42"]
        )

    def test_desktop_env_scrubs_secrets_and_keeps_display(self):
        with mock.patch.dict(
            os.environ,
            {"EXAMPLE_API_SECRET": "top-secret-val", "WAYLAND_DISPLAY": "wayland-0"},
            clear=False,
        ):
            env = desktop_env()
        self.assertNotIn("EXAMPLE_API_SECRET", env)
        self.assertEqual(env.get("WAYLAND_DISPLAY"), "wayland-0")


class DesktopControllerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.apps_dir = _write_apps(self.root / "applications")

    def controller(self, **kw) -> DesktopController:
        return DesktopController(cwd=self.root, app_dirs=[self.apps_dir], **kw)

    def test_open_app_spawns_detached_session_and_records_audit(self):
        dk = self.controller()
        fake_proc = mock.Mock()
        fake_proc.pid = 4242
        fake_proc.poll.return_value = None
        fake_proc.stderr = io.StringIO("")
        with (
            mock.patch("subprocess.Popen", return_value=fake_proc) as popen,
            mock.patch("time.sleep"),
        ):
            msg = dk.open_app("spotify")
        self.assertIn("Spotify (Launcher)", msg)
        self.assertIn("pid=4242", msg)
        args, kwargs = popen.call_args
        self.assertEqual(args[0], ["spotify-launcher"])
        self.assertTrue(kwargs["start_new_session"])
        self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(len(dk.audit), 1)
        self.assertEqual(
            (dk.audit[0].action, dk.audit[0].target), ("open_app", "spotify")
        )

    def test_media_status_and_play_over_mpris_dbus(self):
        dk = self.controller()
        list_reply = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout='   string "org.mpris.MediaPlayer2.spotify"\n',
            stderr="",
        )
        state_reply = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout='   variant       string "Playing"\n',
            stderr="",
        )
        meta_reply = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout='dict entry( string "xesam:title" variant string "Strobe" )\n'
            'dict entry( string "xesam:artist" variant array [ string "deadmau5" ] )\n',
            stderr="",
        )
        play_reply = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="", stderr=""
        )
        with (
            mock.patch("shutil.which", return_value="/usr/bin/dbus-send"),
            mock.patch(
                "subprocess.run",
                side_effect=[
                    list_reply,
                    state_reply,
                    meta_reply,
                    list_reply,
                    play_reply,
                ],
            ),
        ):
            status = dk.media("status", player="spotify")
            played = dk.media("play", player="spotify")
        self.assertEqual(status, "spotify: Playing — Strobe by deadmau5")
        self.assertEqual(played, "spotify: Play executed")

    def test_media_play_autolaunches_spotify_when_not_running(self):
        dk = self.controller()
        empty_bus = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="", stderr=""
        )
        fake_proc = mock.Mock(pid=5150, stderr=io.StringIO(""))
        fake_proc.poll.return_value = None
        with (
            mock.patch("shutil.which", return_value="/usr/bin/dbus-send"),
            mock.patch("subprocess.run", return_value=empty_bus),
            mock.patch("subprocess.Popen", return_value=fake_proc) as popen,
            mock.patch("time.sleep"),
        ):
            out = dk.media("play", player="spotify")
            dk._cold_start_thread.join(timeout=5)
        popen.assert_called_once()
        self.assertIn("Spotify is starting up", out)
        self.assertIn("automatically when ready", out)

    def test_media_play_cold_start_fires_play_async_when_spotify_appears(self):
        dk = self.controller()
        play_reply = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="", stderr=""
        )
        with (
            mock.patch("shutil.which", return_value="/usr/bin/dbus-send"),
            mock.patch("subprocess.run", return_value=play_reply) as run,
            mock.patch("time.sleep"),
            mock.patch.object(
                dk, "_pick_mpris", side_effect=[None, "org.mpris.MediaPlayer2.spotify"]
            ),
        ):
            t = dk._play_when_ready("play")
            t.join(timeout=5)
        self.assertFalse(t.is_alive())
        cmd = run.call_args[0][0]
        self.assertIn("--dest=org.mpris.MediaPlayer2.spotify", cmd)
        self.assertIn("org.mpris.MediaPlayer2.Player.Play", cmd)
        self.assertEqual(dk.audit[-1].outcome, "Play executed")

    def test_media_play_cold_start_gives_up_and_audits(self):
        dk = self.controller()
        with (
            mock.patch("shutil.which", return_value="/usr/bin/dbus-send"),
            mock.patch("subprocess.run") as run,
            mock.patch("time.sleep"),
            mock.patch.object(dk, "_pick_mpris", return_value=None),
        ):
            t = dk._play_when_ready("play", tries=3)
            t.join(timeout=5)
        self.assertFalse(t.is_alive())
        run.assert_not_called()
        self.assertEqual(dk.audit[-1].outcome, "gave up waiting for MPRIS")

    def test_volume_reads_and_sets_pipewire_wpctl(self):
        dk = self.controller()
        get_vol = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="Volume: 0.45\n", stderr=""
        )
        set_vol = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="", stderr=""
        )
        unmute_vol = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="", stderr=""
        )
        after_vol = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="Volume: 0.60\n", stderr=""
        )

        def which_wpctl(name):
            return "/usr/bin/wpctl" if name == "wpctl" else None

        with (
            mock.patch("shutil.which", side_effect=which_wpctl),
            mock.patch(
                "subprocess.run", side_effect=[get_vol, set_vol, unmute_vol, after_vol]
            ) as run_mock,
        ):
            self.assertEqual(dk.volume("status"), "Volume: 45%")
            self.assertEqual(dk.volume("set", 60), "Volume: 60%")
            self.assertEqual(
                run_mock.call_args_list[1][0][0],
                ["wpctl", "set-volume", "-l", "1.5", "@DEFAULT_AUDIO_SINK@", "60%"],
            )

    def test_safety_refusals_block_mutating_git_and_package_installs(self):
        self.assertIsNotNone(
            refusal_reason(["git", "commit", "-m", "x"], "git commit -m x")
        )
        self.assertIsNotNone(
            refusal_reason(["pip", "install", "demo"], "pip install demo")
        )
        dk = self.controller(auto_approve=True)
        with self.assertRaises(WorkspaceError):
            dk.host_run("pip install demo")

    def test_host_run_requires_approval_unless_allowed_or_auto(self):
        dk_no_confirm = self.controller(confirm=None, auto_approve=False)
        with self.assertRaises(WorkspaceError):
            dk_no_confirm.host_run("uname -s")

        asked = []
        dk_confirm = self.controller(
            confirm=lambda q, d: asked.append((q, d)) or True, auto_approve=False
        )
        done = subprocess.CompletedProcess(
            args=["uname", "-s"], returncode=0, stdout="Linux\n", stderr=""
        )
        with mock.patch("subprocess.run", return_value=done):
            out = dk_confirm.host_run("uname -s")
        self.assertEqual(len(asked), 1)
        self.assertIn("Linux", out)

        dk_decline = self.controller(confirm=lambda q, d: False, auto_approve=False)
        with self.assertRaises(WorkspaceError):
            dk_decline.host_run("uname -s")

    def test_git_op_routes_mutating_branch_worktree_and_output_flags_to_approval(self):
        asked = []
        dk = self.controller(
            confirm=lambda q, d: asked.append((q, d)) or False, auto_approve=False
        )
        for act, args in (
            ("branch", "-D feature"),
            ("branch", "new-branch"),
            ("branch", "--set-upstream-to=origin/main"),
            ("worktree", "remove --force /tmp/other"),
            ("worktree", "add /tmp/other main"),
            ("diff", "--output=/tmp/patch.txt"),
            ("log", "--ext-diff -n 1"),
        ):
            asked.clear()
            with mock.patch("subprocess.run") as run_mock:
                with self.assertRaises(WorkspaceError, msg=f"{act} {args}"):
                    dk.git_op(act, path=self.root, args=args)
                run_mock.assert_not_called()
            self.assertEqual(
                len(asked), 1, f"expected approval prompt for {act} {args}"
            )

        done = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="ok\n", stderr=""
        )
        for act, args in (
            ("branch", "-vv"),
            ("branch", "--merged main"),
            ("worktree", "list --porcelain"),
            ("log", "--oneline -n 5"),
        ):
            with mock.patch("subprocess.run", return_value=done) as run_mock:
                out = dk.git_op(act, path=self.root, args=args)
                run_mock.assert_called_once()
            self.assertIn("exit=0", out)


class MindAndSurfaceIntegrationTests(base.MindCase):
    def setUp(self):
        super().setUp()
        self.apps_dir = _write_apps(self.base / "applications")
        self.dk = DesktopController(cwd=self.base, app_dirs=[self.apps_dir])

    def test_mind_without_workspace_still_executes_open_app_and_records_audit(self):
        mind = self.mind(
            '<tool>open_app {"app": "spotify"}</tool>',
            "Opened Spotify for you.",
            desktop=self.dk,
        )
        self.assertIsNone(mind.workspace)
        self.assertIn("open_app", mind.tools())
        self.assertIn("media", mind.tools())
        self.assertIn("volume", mind.tools())

        fake_proc = mock.Mock(pid=7777, stderr=io.StringIO(""))
        fake_proc.poll.return_value = None
        conv = mind.start()
        with (
            mock.patch("subprocess.Popen", return_value=fake_proc) as popen,
            mock.patch("time.sleep"),
        ):
            reply = mind.chat(conv, "open spotify")
        popen.assert_called_once()
        self.assertEqual(reply.text, "Opened Spotify for you.")
        tool_turns = mind.store.turns(conv, roles=("tool",))
        self.assertEqual(len(tool_turns), 1)
        self.assertEqual(tool_turns[0].meta["audit"][0]["action"], "open_app")

    def test_mind_filters_stale_pre_desktop_refusal_hallucinations_from_context(self):
        mind = self.mind("Launching Spotify now.", desktop=self.dk)
        conv = mind.start("old poisoned chat")
        mind.store.append(conv, "user", "open spotify")
        mind.store.append(
            conv,
            "assistant",
            "I don't have the capability to run commands directly on your machine. "
            "Use automation tools like ansible, puppet, or chef to manage permissions.",
        )
        mind.chat(conv, "try opening spotify again")
        _, messages = self.chat.calls[-1]
        joined = "\n".join(m.content for m in messages)
        self.assertNotIn("ansible, puppet, or chef", joined)
        self.assertIn("earlier reply predated desktop tools", joined)

    def test_cli_slash_commands_and_mcp_kgirl_desktop_tool(self):
        mind = self.mind(desktop=self.dk)
        conv = mind.start()
        fake_proc = mock.Mock(pid=8888, stderr=io.StringIO(""))
        fake_proc.poll.return_value = None
        buf = io.StringIO()
        with (
            mock.patch("subprocess.Popen", return_value=fake_proc),
            mock.patch("time.sleep"),
            redirect_stdout(buf),
        ):
            cli_mind._slash(mind, conv, "app", "spotify", lambda m: None)
        self.assertIn("Spotify (Launcher)", buf.getvalue())

        srv = MCPServer(self.a)
        self.addCleanup(srv.close)
        self.assertIn("kgirl_desktop", srv.tools)
        with mock.patch(
            "kgirl.harness.mind.desktop._application_dirs", return_value=[self.apps_dir]
        ):
            resp = srv.handle(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "kgirl_desktop",
                        "arguments": {
                            "action": "system_info",
                            "what": "apps",
                            "query": "spotify",
                        },
                    },
                }
            )
        text = resp["result"]["content"][0]["text"]
        self.assertFalse(resp["result"]["isError"], text)
        self.assertIn("spotify-launcher", text)


if __name__ == "__main__":
    unittest.main()
