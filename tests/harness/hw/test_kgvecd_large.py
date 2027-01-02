"""kgvecd with a matrix whose payload lies past 2^31 and 2^32 bytes. Built and run locally; no router needed.

The matrix is a sparse file (apparent size about 4.9 GB, a few MB really on disk): every row is zero except the
last one, which holds the query. If an offset wraps, the daemon reads the wrong rows and the planted row's score
comes back as 0 instead of the dimension.
"""
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kgirl.harness.atlas.retrieval import RemoteError, VectorPipe
from kgirl.harness.atlas.vectors import HEADER, HEADER_FMT, MAGIC, Matrix, VERSION, write_matrix

SRC = Path(__file__).resolve().parents[3] / "src/kgirl/harness/atlas/router/kgvecd.c"
CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
DIM = 2048
N = 2_100_000          # (N - 1) * DIM is past 2^32; the vals block starts near 0.6 GB and ends near 4.9 GB
PLANTED_ID = 4_242_424_242


def sparse_matrix(path: Path) -> int:
    db = DIM // 8
    bits_at = HEADER + 4 * N
    vals_at = bits_at + N * db
    size = vals_at + N * DIM
    with open(path, "wb") as f:
        f.write(struct.pack(HEADER_FMT, MAGIC, VERSION, N, DIM, 1.0, b"big").ljust(HEADER, b"\0"))
        f.seek(HEADER + 4 * (N - 1))
        f.write(struct.pack("<I", PLANTED_ID))
        f.seek(bits_at + (N - 1) * db)
        f.write(b"\xff" * db)
        f.seek(vals_at + (N - 1) * DIM)
        f.write(b"\x01" * DIM)
        f.truncate(size)
    return size


@unittest.skipUnless(CC, "needs a C compiler")
class LargeMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.bin = cls.dir / "kgvecd"
        subprocess.run([CC, "-O2", str(SRC), "-o", str(cls.bin)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_payload_past_4_gib_is_read_from_the_right_place(self):
        path = self.dir / "big.kgvm"
        size = sparse_matrix(path)
        self.assertGreater(size, 2 ** 32)
        if os.stat(path).st_blocks * 512 > 200 * 2 ** 20:
            self.skipTest("this filesystem does not keep the file sparse")
        client = VectorPipe([str(self.bin), str(path)], connect_timeout=60.0)
        self.addCleanup(client.close)
        self.assertEqual((client.count, client.dim), (N, DIM))
        hits = client.search(b"\xff" * (DIM // 8), b"\x01" * DIM, 1, 1, 120.0)
        self.assertEqual(hits, [(PLANTED_ID, DIM)])

    def test_a_small_matrix_still_ranks_exactly_as_python_does(self):
        rng = np.random.default_rng(11)
        vecs = rng.standard_normal((300, 64)).astype(np.float32)
        path = self.dir / "small.kgvm"
        write_matrix(path, list(range(10, 310)), vecs, "demo")
        m = Matrix(path)
        client = VectorPipe([str(self.bin), str(path)])
        self.addCleanup(client.close)
        for q in vecs[:10]:
            bits, vals = m.encode_query(q)
            for k, shortlist in ((10, 50), (1, 1), (40, 300)):
                self.assertEqual(client.search(bits, vals, k, shortlist, 5.0), m.search(bits, vals, k, shortlist))

    def test_a_truncated_or_wrong_size_file_is_still_refused(self):
        path = self.dir / "cut.kgvm"
        write_matrix(path, [1, 2], np.ones((2, 16), dtype=np.float32), "demo")
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(RemoteError):
            VectorPipe([str(self.bin), str(path)], connect_timeout=2.0)
        tiny = self.dir / "tiny.kgvm"
        tiny.write_bytes(b"KGVM")
        with self.assertRaises(RemoteError):
            VectorPipe([str(self.bin), str(tiny)], connect_timeout=2.0)


if __name__ == "__main__":
    unittest.main()
