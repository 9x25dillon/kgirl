"""The index leaves a repo-root `legacy/` folder out by default; KGIRL_INDEX_LEGACY=1 brings it back."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kgirl.harness.atlas.chunks import committed_files
from kgirl.harness.atlas.store import _walk, skip_top_level


def _tree(root: Path) -> None:
    for rel in ("legacy/old.py", "src/pkg/legacy/nested.py", "src/pkg/new.py", "top.py"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("def f():\n    return 1\n")


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false",
                    "-C", str(root), *args], check=True, capture_output=True)


class IndexLegacySkip(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        _tree(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_walk_skips_root_legacy_only(self):
        with mock.patch.dict(os.environ, {"KGIRL_INDEX_LEGACY": ""}):
            paths = {rel for rel, _, _ in _walk(self.root)}
        self.assertNotIn("legacy/old.py", paths)
        self.assertIn("src/pkg/legacy/nested.py", paths)   # a nested folder named legacy is ordinary code
        self.assertIn("src/pkg/new.py", paths)
        self.assertIn("top.py", paths)

    def test_override_indexes_legacy(self):
        with mock.patch.dict(os.environ, {"KGIRL_INDEX_LEGACY": "1"}):
            self.assertFalse(skip_top_level("legacy"))
            paths = {rel for rel, _, _ in _walk(self.root)}
        self.assertIn("legacy/old.py", paths)

    def test_committed_files_skip_root_legacy(self):
        _git(self.root, "init", "-q")
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "-m", "fixture")
        with mock.patch.dict(os.environ, {"KGIRL_INDEX_LEGACY": ""}):
            paths = {rel for rel, _, _ in committed_files(self.root)}
        self.assertNotIn("legacy/old.py", paths)
        self.assertIn("src/pkg/legacy/nested.py", paths)
        self.assertIn("top.py", paths)


if __name__ == "__main__":
    unittest.main()
