"""Never invoke a real privileged program, deletion or credential read."""

import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kgirl.harness.agent_service.policy import CommandPolicy
from kgirl.harness.mind.desktop import refusal_reason
from kgirl.harness.mind.workspace import Workspace, WorkspaceError


class OwnerRestrictions(unittest.TestCase):
    def test_files_refused_before_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(tmp, auto_edit=True, full_exec=True)
            for name in (
                ".env",
                ".env.example",
                ".envrc",
                ".environment",
                "sub/.ENV-local",
                "Main Wallet 1.json",
                "secrets/config",
                "app.key",
                "keys/id",
                "tokens.txt",
                "id_ed25519",
                ".ssh/config",
                "api_token",
                "credentials.json",
            ):
                with self.subTest(name=name), patch.object(Path, "read_bytes") as read:
                    with self.assertRaises(WorkspaceError):
                        ws.resolve(name, write=True)
                    with self.assertRaises(WorkspaceError):
                        ws.read(name)
                    read.assert_not_called()
            self.assertEqual(
                ws.resolve("tokenizer.py"), Path(tmp).resolve() / "tokenizer.py"
            )

    def test_denied_even_with_explicit_permission(self):
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.run") as spawn:
            ws = Workspace(tmp, auto_edit=True, full_exec=True)
            for argv in (
                [
                    ["/usr/bin/" + name, "true"]
                    for name in ("sudo", "su", "doas", "pkexec")
                ]
                + [
                    ["rm", flag, "fixture"]
                    for flag in (
                        "-r",
                        "-R",
                        "-f",
                        "-rf",
                        "-fr",
                        "--recursive",
                        "--force",
                    )
                ]
                + [
                    ["cat", ".envrc"],
                    ["cat", "secrets/a"],
                    ["cat", "wallet.dat"],
                    ["env", "sudo", "true"],
                    ["cat", "tokens.json"],
                    ["tool", "--file=.env.test"],
                ]
            ):
                cmd = shlex.join(argv)
                policy = CommandPolicy(extra_allowed=[argv], allow_safe_exec=True)
                with self.subTest(program=argv[0]):
                    with self.assertRaises(PermissionError):
                        policy.parse_and_check(cmd, Path(tmp))
                    with self.assertRaises(WorkspaceError):
                        ws.run(cmd)
                    with self.assertRaises(WorkspaceError):
                        ws.execute(argv)
                    self.assertTrue(refusal_reason(argv, cmd, full_exec=True))
            spawn.assert_not_called()

    def test_normal_commands_still_allowed(self):
        argv = ["python3", "-m", "pytest", "-q"]
        policy = CommandPolicy(extra_allowed=[argv])
        self.assertEqual(policy.parse_and_check(shlex.join(argv), Path.cwd())[0], argv)
