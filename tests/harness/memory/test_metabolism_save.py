"""Metabolism.save holds its lock from the snapshot to the rename, so racing saves cannot leave older state on disk."""

import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import tests.harness._fixtures  # noqa: F401  (sys.path)
from kgirl.harness import metabolism as mod
from kgirl.harness.metabolism import Metabolism


class SaveOrder(unittest.TestCase):
    def test_lock_is_held_across_the_rename(self):
        with tempfile.TemporaryDirectory() as d:
            m = Metabolism(Path(d) / "life.json")
            held = []
            real = os.replace

            def replace(src, dst):
                # another thread must not get the lock while the file is being swapped in
                got = []
                t = threading.Thread(target=lambda: got.append(m._lock.acquire(timeout=0.05)))
                t.start()
                t.join()
                if got and got[0]:
                    m._lock.release()
                held.append(not got[0])
                return real(src, dst)

            with mock.patch.object(mod.os, "replace", replace):
                m.save()
            self.assertEqual(held, [True])
            self.assertTrue((Path(d) / "life.json").is_file())


if __name__ == "__main__":
    unittest.main()
