"""Regression cases for checksum reporting and archive preservation."""
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kgirl.unified.portal import write_portal
from kgirl.unified.registry import live_portal_path
from kgirl.unified.verification import verify_collection


class ReleaseChecks(unittest.TestCase):
    def test_checks_bytes_and_rejects_unsafe_entries(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = root / "MANIFEST.json"
            manifest.write_bytes(b"{}")
            checksum = hashlib.sha256(b"{}").hexdigest()
            entry = f"{checksum}  MANIFEST.json\n"
            sums = root / "SHA256SUMS"
            self.assertEqual(verify_collection(root), "UNCHECKED")
            sums.write_text(entry)
            self.assertEqual(verify_collection(root), "VERIFIED")
            manifest.write_bytes(b"[]")
            self.assertEqual(verify_collection(root), "FAILED")
            manifest.write_bytes(b"{}")
            (root / "alias").symlink_to(manifest)
            for name in ("alias", "../MANIFEST.json", "MANIFEST.json", "/MANIFEST.json"):
                sums.write_text(entry + f"{checksum}  {name}\n")
                self.assertEqual(verify_collection(root), "FAILED")
            for invalid in ("", "invalid", f"{checksum}  missing"):
                sums.write_text(invalid)
                self.assertEqual(verify_collection(root), "FAILED")

    def test_sealed_destination_is_protected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with patch.dict(os.environ, {"XDG_STATE_HOME": td}):
                dest = live_portal_path()
                self.assertTrue(dest.is_relative_to(root))
                (root / "SHA256SUMS").touch()
                with self.assertRaisesRegex(ValueError, "sealed"):
                    write_portal(dest)
                self.assertFalse(dest.exists())
