import os
import unittest
from unittest import mock

from kgirl.harness import cpu


def square_with_pid(x):
    return (x * x, os.getpid())


def boom(x):
    if x == 3:
        raise ValueError("three")
    return x


class CpuMapTests(unittest.TestCase):
    def tearDown(self):
        cpu.shutdown()

    def test_order_is_kept_and_work_runs_in_other_processes(self):
        with mock.patch.dict(os.environ, {"KGIRL_CPU_WORKERS": "2"}):
            got = cpu.cpu_map(square_with_pid, range(12))
        self.assertEqual([g[0] for g in got], [i * i for i in range(12)])
        self.assertNotIn(os.getpid(), {g[1] for g in got})

    def test_a_lambda_does_not_pickle_and_runs_in_process(self):
        with mock.patch.dict(os.environ, {"KGIRL_CPU_WORKERS": "2"}):
            got = cpu.cpu_map(lambda x: (x + 1, os.getpid()), [1, 2, 3])
        self.assertEqual([g[0] for g in got], [2, 3, 4])
        self.assertEqual({g[1] for g in got}, {os.getpid()})

    def test_an_item_that_does_not_pickle_falls_back_too(self):
        items = [lambda: 1, lambda: 2]
        with mock.patch.dict(os.environ, {"KGIRL_CPU_WORKERS": "2"}):
            self.assertEqual(cpu.cpu_map(lambda f: f(), items), [1, 2])

    def test_zero_workers_runs_in_process(self):
        with mock.patch.dict(os.environ, {"KGIRL_CPU_WORKERS": "0"}):
            self.assertEqual(cpu.cpu_workers(), 0)
            got = cpu.cpu_map(square_with_pid, [1, 2, 3])
        self.assertEqual({g[1] for g in got}, {os.getpid()})
        self.assertIsNone(cpu._pool)

    def test_worker_count_default_and_bad_values(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("KGIRL_CPU_WORKERS", None)
            with mock.patch("os.cpu_count", return_value=16):
                self.assertEqual(cpu.cpu_workers(), 12)
            with mock.patch("os.cpu_count", return_value=2):
                self.assertEqual(cpu.cpu_workers(), 1)
            with mock.patch("os.cpu_count", return_value=None):
                self.assertEqual(cpu.cpu_workers(), 1)
            os.environ["KGIRL_CPU_WORKERS"] = "lots"
            with mock.patch("os.cpu_count", return_value=16):
                self.assertEqual(cpu.cpu_workers(), 12)
            os.environ["KGIRL_CPU_WORKERS"] = "-3"
            self.assertEqual(cpu.cpu_workers(), 0)

    def test_an_error_inside_fn_is_raised_not_swallowed(self):
        with mock.patch.dict(os.environ, {"KGIRL_CPU_WORKERS": "2"}):
            with self.assertRaises(ValueError):
                cpu.cpu_map(boom, [1, 2, 3, 4])

    def test_empty_and_single_item_inputs(self):
        with mock.patch.dict(os.environ, {"KGIRL_CPU_WORKERS": "2"}):
            self.assertEqual(cpu.cpu_map(abs, []), [])
            self.assertEqual(cpu.cpu_map(abs, [-4]), [4])
        self.assertIsNone(cpu._pool)


if __name__ == "__main__":
    unittest.main()
