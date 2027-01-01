"""Offline unit tests for kgirl.unified (zero live daemon, mic, screen, or network access)."""

from __future__ import annotations

import io
import json
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from kgirl.unified import __main__ as cli
from kgirl.unified.launch import launch, resolve_target
from kgirl.unified.portal import render_portal_html, write_portal
from kgirl.unified.registry import (
    COMPONENTS,
    BackupTarget,
    load_backup_targets,
    registry_dict,
)
from kgirl.unified.status import collect_status, format_status_text


class UnifiedTests(unittest.TestCase):
    def test_registry_has_unique_ids_and_is_public_safe(self) -> None:
        ids = [c.id for c in COMPONENTS]
        self.assertEqual(len(ids), len(set(ids)))
        reg_src = (SRC / "kgirl" / "unified" / "registry.py").read_text(
            encoding="utf-8"
        )
        self.assertIsNone(re.search(r"/home/[A-Za-z0-9_.-]+", reg_src))
        self.assertIsNone(
            re.search(
                r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
                reg_src,
            )
        )
        self.assertNotIn("run/media/", reg_src)
        d = registry_dict({"reviewed_sources": [{"path": "/tmp/a"}]})
        self.assertEqual(len(d["reviewed_sources"]), 1)

    def test_backup_targets_load_from_env_and_manifest(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"KGIRL_BACKUP_SSD2": "/tmp/ssd2", "KGIRL_BACKUP_HDD": "/tmp/hdd"},
            clear=False,
        ):
            ids = [t.id for t in load_backup_targets()]
            self.assertEqual(ids, ["ssd1", "ssd2", "hdd"])
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KGIRL_BACKUP_SSD2", None)
            os.environ.pop("KGIRL_BACKUP_HDD", None)
            loaded = load_backup_targets(
                {
                    "backup_targets": [
                        {"id": "ssd1", "label": "Primary", "path": "/tmp/p1"}
                    ]
                }
            )
            self.assertEqual([t.id for t in loaded], ["ssd1"])

    def test_status_probes_are_read_only_and_mockable(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            col = root / "col"
            col.mkdir()
            (col / "MANIFEST.json").write_text(
                json.dumps(
                    {
                        "created": "2027-01-01",
                        "items": [{"a": 1}],
                        "reviewed_sources": [{"path": f"/p/{i}"} for i in range(14)],
                    }
                ),
                encoding="utf-8",
            )
            (col / "SHA256SUMS").write_text("", encoding="utf-8")
            snap = collect_status(
                home=root / "home",
                flot=root / "flot",
                collection=col,
                backup_targets=(BackupTarget("ssd1", "SSD 1", col, "primary"),),
                port_probe=lambda host, port, timeout: port == 8770,
                sock_probe=lambda path: True,
            )
            self.assertTrue(snap["services"]["daemon"]["up"])
            self.assertTrue(snap["services"]["studio"]["up"])
            self.assertFalse(snap["services"]["ollama"]["up"])
            self.assertTrue(snap["backups"]["ssd1"]["has_manifest"])
            text = format_status_text(snap)
            self.assertIn("kgirl-unified", text)
            self.assertIn("14 sources reviewed", text)

    def test_resolve_and_launch_do_not_invoke_shell(self) -> None:
        seen = []
        rc = launch("dual", ["status"], runner=lambda argv: (seen.append(argv), 0)[1])
        self.assertEqual(rc, 0)
        self.assertEqual(seen[0][-1], "status")
        with self.assertRaises(ValueError):
            resolve_target("does-not-exist")

    def test_portal_escapes_html_and_has_no_external_cdns(self) -> None:
        html_out = render_portal_html(
            manifest={
                "created": "2027-01-01",
                "reviewed_sources": [
                    {
                        "path": "<script>bad</script>",
                        "kind": "file",
                        "classification": "INTERNAL",
                        "role": "test",
                    }
                ],
                "items": [
                    {
                        "relative_path": "a/b.py",
                        "classification": "PUBLIC",
                        "file_size": 12,
                        "sha256": "abcd1234" * 8,
                        "preservation_status": "copied",
                    }
                ],
                "excluded": [],
                "worktrees": [],
            },
            status_snap={
                "services": {},
                "backups": {},
                "services_up": 0,
                "services_total": 0,
            },
            aur_info={
                "status": "STAGED",
                "package": "kgirl-unified-2027.01.01-1-any.pkg.tar.zst",
            },
        )
        self.assertNotIn("<script>bad</script>", html_out)
        self.assertIn("&lt;script&gt;bad&lt;/script&gt;", html_out)
        self.assertNotIn("https://cdn.", html_out)
        with tempfile.TemporaryDirectory() as td:
            out = write_portal(
                Path(td) / "index.html", manifest_path=Path(td) / "missing.json"
            )
            self.assertTrue(out.is_file())

    def test_control_is_reachable(self) -> None:
        with redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(cli.main(["control", "modules"]), 0)
        self.assertIn("neutronics", buf.getvalue())

    def test_cli_list_status_and_portal(self) -> None:
        with redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(cli.main(["list", "--category", "safety"]), 0)
        self.assertIn("temper", buf.getvalue())
        with tempfile.TemporaryDirectory() as td:
            out_html = Path(td) / "portal.html"
            with mock.patch.dict(os.environ, {"KGIRL_COLLECTION_DIR": td}, clear=False):
                with redirect_stdout(io.StringIO()) as st_buf:
                    self.assertEqual(cli.main(["status", "--json"]), 0)
                parsed = json.loads(st_buf.getvalue())
                self.assertIn("components_total", parsed)
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        cli.main(["portal", "--no-open", "--out", str(out_html)]), 0
                    )
                self.assertTrue(out_html.is_file())


if __name__ == "__main__":
    unittest.main()
