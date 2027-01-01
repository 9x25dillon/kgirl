import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kgirl.harness import edge_startup


class EdgeStartupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name) / "kgirl"
        self.popen = mock.Mock()
        self.popen.side_effect = [mock.Mock(pid=101), mock.Mock(pid=102), mock.Mock(pid=103)]

    def test_starts_existing_edge_commands_and_records_them(self):
        with mock.patch.dict(os.environ, {"KGIRL_EDGE_AUTOSTART": "1"}, clear=False),              mock.patch.object(edge_startup.shutil, "which", side_effect=lambda name: f"/bin/{name}"),              mock.patch.object(edge_startup.subprocess, "Popen", self.popen):
            result = edge_startup.start_edge_resources(self.home)

        self.assertTrue(result["enabled"])
        self.assertEqual(
            {name: item["state"] for name, item in result["resources"].items()},
            {"pocket": "started", "vault": "started", "router": "started"},
        )
        commands = [call.args[0] for call in self.popen.call_args_list]
        self.assertEqual(commands[0][1:], ["watch"])
        self.assertEqual(commands[1][1:], ["run"])
        self.assertEqual(commands[2][1:], ["--no-refresh"])
        saved = json.loads((self.home / "edge" / "startup.json").read_text())
        self.assertEqual(saved["resources"]["router"]["pid"], 103)

    def test_missing_commands_are_skipped_without_starting_processes(self):
        with mock.patch.object(edge_startup.shutil, "which", return_value=None),              mock.patch.object(edge_startup.subprocess, "Popen") as popen:
            result = edge_startup.start_edge_resources(self.home)

        self.assertEqual({v["state"] for v in result["resources"].values()}, {"skipped"})
        popen.assert_not_called()

    def test_existing_watcher_pid_is_reused(self):
        edge = self.home / "edge"
        edge.mkdir(parents=True)
        (edge / "pocket.pid").write_text("4242")
        with mock.patch.object(edge_startup, "_pid_alive", return_value=True),              mock.patch.object(edge_startup.shutil, "which", side_effect=lambda name: f"/bin/{name}"),              mock.patch.object(edge_startup.subprocess, "Popen", side_effect=[mock.Mock(pid=102), mock.Mock(pid=103)]) as popen:
            result = edge_startup.start_edge_resources(self.home)

        self.assertEqual(result["resources"]["pocket"]["state"], "running")
        self.assertEqual(result["resources"]["pocket"]["pid"], 4242)
        self.assertEqual(popen.call_count, 2)

    def test_disabled_mode_has_no_files_or_processes(self):
        with mock.patch.dict(os.environ, {"KGIRL_EDGE_AUTOSTART": "0"}, clear=False),              mock.patch.object(edge_startup.subprocess, "Popen") as popen:
            result = edge_startup.start_edge_resources(self.home)

        self.assertFalse(result["enabled"])
        self.assertFalse(self.home.exists())
        popen.assert_not_called()

    def test_read_is_side_effect_free(self):
        self.assertEqual(edge_startup.read_edge_resources(self.home)["resources"], {})
        self.home.joinpath("edge").mkdir(parents=True)
        self.home.joinpath("edge", "startup.json").write_text(json.dumps({"resources": {"pocket": "ok"}}))
        self.assertEqual(edge_startup.read_edge_resources(self.home)["resources"], {"pocket": "ok"})


if __name__ == "__main__":
    unittest.main()
