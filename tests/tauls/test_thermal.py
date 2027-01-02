"""Synthetic-temperature and clock-provenance regression tests for `kgirl.tauls.thermal`,
`session_evolve`, and `train`.

Offline: no GPU or `nvidia-smi` binary required.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import tests.tauls  # noqa: F401  (sys.path)
from kgirl.tauls.thermal import (
    GpuThermalReading,
    ThermalAbortError,
    ThermalGuard,
    ThermalThresholds,
    parse_smi_telemetry_csv,
    parse_smi_temperature_section,
    query_gpu_telemetry,
    query_thermal_thresholds,
)

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False

SAMPLE_SMI_TEMP_SECTION = """
==============NVSMI LOG==============
GPU 00000000:01:00.0
    Temperature
        GPU Current Temp                  : 41 C
        GPU T.Limit Temp                  : 47 C
        GPU Shutdown Temp                 : 93 C
        GPU Slowdown Temp                 : 88 C
        GPU Max Operating Temp            : 83 C
        GPU Target Temperature            : 83 C
"""


class ThermalParsingAndEnvelopeTests(unittest.TestCase):
    def test_parses_nvidia_smi_thresholds_strictly_below_83_88_throttle_band(self):
        th = parse_smi_temperature_section(SAMPLE_SMI_TEMP_SECTION)
        self.assertEqual(th.source, "nvidia-smi")
        self.assertEqual(th.throttle_band_lo_c, 83.0)
        self.assertEqual(th.throttle_band_hi_c, 88.0)
        self.assertEqual(th.shutdown_c, 93.0)
        self.assertLess(th.pause_c, 83.0)
        self.assertEqual(th.pause_c, 80.0)
        self.assertEqual(th.resume_c, 74.0)
        self.assertEqual(th.abort_c, 85.0)
        self.assertEqual(th.critical_alert_c, 95.0)

    def test_query_helpers_use_injected_runner_and_parse_clocks(self):
        def fake_runner(cmd, **kw):
            if "-q" in cmd:
                return subprocess.CompletedProcess(cmd, 0, SAMPLE_SMI_TEMP_SECTION, "")
            return subprocess.CompletedProcess(cmd, 0, "62.0, 1965, 2085, 7750, 178.4, 250.0, Not Active, Not Active\n", "")

        th = query_thermal_thresholds(runner=fake_runner)
        self.assertEqual(th.pause_c, 80.0)
        reading = query_gpu_telemetry(runner=fake_runner)
        self.assertIsNotNone(reading)
        self.assertEqual((reading.temp_c, reading.sm_clock_mhz, reading.max_sm_clock_mhz, reading.mem_clock_mhz),
                         (62.0, 1965.0, 2085.0, 7750.0))
        self.assertFalse(reading.throttled)

        throttled = parse_smi_telemetry_csv("84.5, 1515, 2085, 7750, 245.0, 250.0, Active, Not Active")
        self.assertTrue(throttled.throttled)


class SyntheticTemperatureTrajectoryTests(unittest.TestCase):
    def test_schmitt_cooldown_pauses_before_throttle_band_and_logs_clock_provenance(self):
        # Trajectory: starts cool (64 C @ 1980 MHz), warms to 81 C (crosses pause_c=80 before 83 C throttle band),
        # cools across 3 polls (79 -> 76 -> 73.5 C), then finishes at 72 C.
        seq = iter([
            GpuThermalReading(temp_c=64.0, sm_clock_mhz=1980.0, max_sm_clock_mhz=2085.0, mem_clock_mhz=7750.0, power_w=165.0),
            GpuThermalReading(temp_c=81.0, sm_clock_mhz=1890.0, max_sm_clock_mhz=2085.0, mem_clock_mhz=7750.0, power_w=238.0),
            GpuThermalReading(temp_c=79.0, sm_clock_mhz=1815.0, max_sm_clock_mhz=2085.0, mem_clock_mhz=7750.0, power_w=110.0),
            GpuThermalReading(temp_c=76.0, sm_clock_mhz=1845.0, max_sm_clock_mhz=2085.0, mem_clock_mhz=7750.0, power_w=95.0),
            GpuThermalReading(temp_c=73.5, sm_clock_mhz=1950.0, max_sm_clock_mhz=2085.0, mem_clock_mhz=7750.0, power_w=90.0),
            GpuThermalReading(temp_c=72.0, sm_clock_mhz=1980.0, max_sm_clock_mhz=2085.0, mem_clock_mhz=7750.0, power_w=160.0),
        ])
        slept: list[float] = []
        logs: list[str] = []
        guard = ThermalGuard(
            thresholds=ThermalThresholds(),
            probe_fn=lambda: next(seq, None),
            sleep_fn=slept.append,
            log_fn=logs.append,
            poll_interval_s=1.5,
            max_cooldown_wait_s=30.0,
        )
        guard.check("step_0")
        resumed = guard.check("step_10")
        self.assertEqual(resumed.temp_c, 73.5)
        guard.check("step_20")

        prov = guard.provenance()
        self.assertTrue(prov["available"])
        self.assertEqual(prov["cooldown_pauses"], 1)
        self.assertAlmostEqual(prov["cooldown_seconds"], 4.5)
        self.assertEqual(len(slept), 3)
        self.assertEqual((prov["temp_c_start"], prov["temp_c_peak"], prov["temp_c_end"]), (64.0, 81.0, 72.0))
        self.assertEqual((prov["sm_clock_mhz_min"], prov["sm_clock_mhz_max"]), (1815.0, 1980.0))
        self.assertAlmostEqual(prov["clock_drop_ratio"], round(1.0 - 1815.0 / 1980.0, 4))

    def test_abort_and_95c_critical_alert_fail_closed(self):
        # 86 C >= abort_c (85 C) -> immediate fail-closed ThermalAbortError
        hot_guard = ThermalGuard(
            thresholds=ThermalThresholds(),
            probe_fn=lambda: GpuThermalReading(temp_c=86.0, sm_clock_mhz=1420.0),
            sleep_fn=lambda s: None,
        )
        with self.assertRaises(ThermalAbortError):
            hot_guard.check("distil")

        # 96 C >= critical_alert_c (95 C) -> critical heat alert recorded + ThermalAbortError
        crit_guard = ThermalGuard(
            thresholds=ThermalThresholds(),
            probe_fn=lambda: GpuThermalReading(temp_c=96.0, sm_clock_mhz=900.0),
            sleep_fn=lambda s: None,
        )
        with self.assertRaises(ThermalAbortError) as ctx:
            crit_guard.check("morph")
        self.assertIn("CRITICAL GPU HEAT ALERT", str(ctx.exception))
        self.assertTrue(any("CRITICAL" in a for a in crit_guard.provenance()["alerts"]))


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class SessionEvolveThermalIntegrationTests(unittest.TestCase):
    def test_session_evolve_logs_clock_provenance_and_aborts_unpromoted_on_overheat(self):
        from kgirl.tauls.session_evolve import SessionEvolveConfig, run_session_evolve

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "corpus"
            src.mkdir()
            (src / "mod.py").write_text("def add(x, y):\n    return x + y\n" * 80, encoding="utf-8")

            # 1. Safe synthetic trajectory: completes and writes clock + temp provenance into manifest.json
            ok_guard = ThermalGuard(
                thresholds=ThermalThresholds(),
                probe_fn=lambda: GpuThermalReading(temp_c=61.5, sm_clock_mhz=1965.0, max_sm_clock_mhz=2085.0, mem_clock_mhz=7750.0),
                sleep_fn=lambda s: None,
            )
            cfg = SessionEvolveConfig(
                state_dir=str(root / "state"),
                roots=[str(src)],
                preset="tiny",
                model_set={"ctx": 32},
                vocab_size=300,
                device="cpu",
                warmup_steps=4,
                distil_rounds=0,
                morph_enabled=False,
                quant_enabled=False,
                rebuild_holo_store=False,
                thermal_check_every=2,
            )
            rep = run_session_evolve(cfg, log=lambda *a: None, thermal_guard_obj=ok_guard)
            self.assertTrue(rep.thermal["available"])
            self.assertEqual(rep.thermal["sm_clock_mhz_end"], 1965.0)
            manifest = json.loads((root / "state" / "active" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["thermal"]["temp_c_peak"], 61.5)
            prev_target = (root / "state" / "active").resolve()

            # 2. Overheat trajectory on generation #2: aborts fail-closed and leaves generation #1 active!
            overheat_guard = ThermalGuard(
                thresholds=ThermalThresholds(),
                probe_fn=lambda: GpuThermalReading(temp_c=87.0, sm_clock_mhz=1350.0),
                sleep_fn=lambda s: None,
            )
            with self.assertRaises(ThermalAbortError):
                run_session_evolve(cfg, log=lambda *a: None, thermal_guard_obj=overheat_guard)
            self.assertEqual((root / "state" / "active").resolve(), prev_target)


if __name__ == "__main__":
    unittest.main()
