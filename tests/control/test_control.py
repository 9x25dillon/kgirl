import contextlib
import io
import json
import os
import tempfile
import unittest
from subprocess import CompletedProcess
from unittest import mock

from kgirl.control import core
from kgirl.control.__main__ import main


class ControlTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = {k: v for k, v in os.environ.items() if k not in {s.env for s in core.SETTINGS.values()}}
        patch = mock.patch.dict(os.environ, {**env, "XDG_CONFIG_HOME": tmp.name}, clear=True)
        patch.start()
        self.addCleanup(patch.stop)

    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch("sys.stdin", io.StringIO()):
            code = main(list(argv))
        return code, out.getvalue() + err.getvalue()

    def test_settings_reach_launched_programs_and_the_shell_wins(self):
        self.assertEqual(self.cli("set", "local-only", "on")[0], 0)
        self.assertEqual(self.cli("set", "desktop", "off")[0], 0)
        self.assertEqual(self.cli("set", "chat-model", "llama3.2:3b")[0], 0)
        seen = {}

        def run(command, env):
            seen.update(env, command=command)
            return CompletedProcess(command, 3)
        self.assertEqual(core.run_module("life", ["--help"], run), 3)
        self.assertEqual((seen["KGIRL_LOCAL_ONLY"], seen["KGIRL_NO_DESKTOP"], seen["KGIRL_CHAT_MODEL"]),
                         ("1", "1", "llama3.2:3b"))
        self.assertEqual(seen["command"][1:], ["-m", "kgirl.life", "--help"])
        os.environ["KGIRL_LOCAL_ONLY"] = "0"
        self.assertEqual(core.environment()["KGIRL_LOCAL_ONLY"], "0")
        self.assertIn(("local-only", "off", "set by KGIRL_LOCAL_ONLY"), [r[:3] for r in core.describe()])

    def test_risky_changes_need_a_yes(self):
        for change in (("set", "cloud-code", "on"), ("set", "sandbox", "off"), ("set", "local-only", "off")):
            code, text = self.cli(*change)
            self.assertEqual(code, 1)
            self.assertIn("Nothing changed", text)
        self.assertEqual(core.load(), {})
        self.assertEqual(self.cli("set", "cloud-code", "on", "--yes")[0], 0)
        self.assertEqual(self.cli("reset", "cloud-code")[0], 0)
        self.assertEqual(core.load(), {})

    def test_reset_cannot_quietly_loosen_local_only(self):
        self.cli("set", "local-only", "on")
        self.assertEqual(self.cli("reset", "local-only")[0], 1)
        self.assertEqual(core.load(), {"local-only": "on"})

    def test_bad_values_and_damaged_files_are_refused(self):
        self.assertEqual(self.cli("set", "sandbox", "maybe")[0], 1)
        self.assertEqual(self.cli("set", "chat-model", "two words")[0], 1)
        core.settings_path().parent.mkdir(parents=True)
        core.settings_path().write_text("{broken")
        self.assertEqual(self.cli("status")[0], 1)
        with self.assertRaises(core.ControlError):
            core.run_module("life", [], lambda *a, **k: self.fail("must not launch"))

    def test_every_module_is_listed(self):
        names = core.modules()
        self.assertEqual(len(names), len({*names}))
        for name in ("harness", "harness.helix", "studio", "dual", "tauls", "iwme", "neutronics", "hookdept"):
            self.assertIn(name, names)
        with self.assertRaises(core.ControlError):
            core.module_command("../evil", [])

    def test_services(self):
        calls, active = [], ["active"]

        def run(command, **_):
            calls.append(command)
            if "show" in command:
                load = "not-found" if "kgirl-qwen4.service" in command else "loaded"
                return CompletedProcess(command, 0, f"LoadState={load}\nActiveState={active[0]}\n", "")
            active[0] = "inactive"
            return CompletedProcess(command, 0, "", "")
        self.assertEqual(core.switch_service("watch", "stop", run), "stopped")
        active[0] = "active"
        self.assertEqual(core.service_state("backup", run), "scheduled")
        self.assertIn(["systemctl", "--user", "stop", "kgirl-watch.service"], calls)
        with self.assertRaisesRegex(core.ControlError, "not installed"):
            core.switch_service("judge", "start", run)
        with mock.patch.object(core, "switch_service", side_effect=AssertionError("must ask first")):
            self.assertEqual(self.cli("stop", "daemon")[0], 1)

    def test_status_json(self):
        with mock.patch.object(core, "service_state", return_value="stopped"):
            code, text = self.cli("status", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(set(json.loads(text)), {"settings", "services", "modules"})


if __name__ == "__main__":
    unittest.main()
