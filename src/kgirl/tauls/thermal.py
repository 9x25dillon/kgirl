"""GPU thermal guard and clock-provenance telemetry for TA-ULS training & nightly session_evolve.

Audit discipline (`v2026-11-30`):
- Turing GPUs (RTX 2080 SUPER 8 GB) enter hardware thermal clock throttling in the **83–88 °C** band.
  Allowing training or benchmark runs into that band silently depresses SM clocks (contaminating wall-clock
  throughput provenance) and risks sustained heat (`>= 95 °C` workstation alert boundary).
- `query_thermal_thresholds()` reads the card's reported `GPU Slowdown Temp`, `GPU Shutdown Temp`, and
  `GPU Target Temperature` from `nvidia-smi -q -d TEMPERATURE`, falling back to conservative Turing defaults
  (`throttle_band = [83.0, 88.0] °C`, `slowdown_c = 88.0 °C`, `shutdown_c = 93.0 °C`).
- `ThermalGuard` enforces a Schmitt-trigger envelope **strictly below the 83–88 °C throttle band**:
    * `pause_c`  = `min(80.0, throttle_band_lo_c - 3.0)`  -> pauses & cools down at **80 °C** before throttling starts
    * `resume_c` = `pause_c - 6.0`                        -> resumes only once cooled to **74 °C**
    * `abort_c`  = `min(85.0, slowdown_c)`                -> aborts fail-closed if heat reaches **85 °C** (or cooldown times out)
    * `critical_alert_c` = `95.0 °C`                      -> immediate critical alert + abort
- Every step/phase check logs SM graphics clock, memory clock, power draw, hardware/software thermal-slowdown
  flags, peak temperature, and clock-drop ratio into structured provenance (`guard.provenance()`).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


class ThermalAbortError(RuntimeError):
    """Raised when GPU temperature crosses `abort_c` / `critical_alert_c` or fails to cool down in time."""


@dataclass(frozen=True)
class GpuThermalReading:
    temp_c: float
    sm_clock_mhz: float | None = None
    max_sm_clock_mhz: float | None = None
    mem_clock_mhz: float | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    hw_thermal_slowdown: bool = False
    sw_thermal_slowdown: bool = False
    ts: float = field(default_factory=time.time)

    @property
    def throttled(self) -> bool:
        return self.hw_thermal_slowdown or self.sw_thermal_slowdown


@dataclass(frozen=True)
class ThermalThresholds:
    throttle_band_lo_c: float = 83.0
    throttle_band_hi_c: float = 88.0
    slowdown_c: float = 88.0
    shutdown_c: float = 93.0
    pause_c: float = 80.0
    resume_c: float = 74.0
    abort_c: float = 85.0
    critical_alert_c: float = 95.0
    source: str = "default_turing_envelope"

    @classmethod
    def from_limits(
        cls,
        *,
        slowdown_c: float = 88.0,
        shutdown_c: float = 93.0,
        target_c: float | None = 83.0,
        pause_c: float | None = None,
        abort_c: float | None = None,
        source: str = "nvidia-smi",
    ) -> "ThermalThresholds":
        band_lo = min(83.0, float(target_c)) if target_c is not None else 83.0
        band_hi = float(slowdown_c)
        eff_pause = float(pause_c) if pause_c is not None else min(80.0, band_lo - 3.0)
        eff_abort = float(abort_c) if abort_c is not None else min(85.0, band_hi)
        if eff_pause >= band_lo:
            eff_pause = band_lo - 2.0
        if eff_abort <= eff_pause:
            eff_abort = eff_pause + 3.0
        eff_resume = eff_pause - 6.0
        return cls(
            throttle_band_lo_c=round(band_lo, 1),
            throttle_band_hi_c=round(band_hi, 1),
            slowdown_c=round(float(slowdown_c), 1),
            shutdown_c=round(float(shutdown_c), 1),
            pause_c=round(eff_pause, 1),
            resume_c=round(eff_resume, 1),
            abort_c=round(eff_abort, 1),
            critical_alert_c=95.0,
            source=source,
        )


def _float_or_none(raw: str) -> float | None:
    s = (raw or "").strip()
    if not s or s.upper() in ("N/A", "[N/A]", "NOT SUPPORTED", "[NOT SUPPORTED]"):
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


def _active_flag(raw: str) -> bool:
    s = (raw or "").strip().lower()
    return s in ("active", "true", "1", "yes")


def parse_smi_temperature_section(text: str) -> ThermalThresholds:
    """Parse `nvidia-smi -q -d TEMPERATURE` output into an envelope strictly below the throttle band."""
    vals: dict[str, float] = {}
    for line in (text or "").splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip().lower()
        num = _float_or_none(v)
        if num is None:
            continue
        if "slowdown" in key:
            vals["slowdown"] = num
        elif "shutdown" in key:
            vals["shutdown"] = num
        elif "target" in key or "max operating" in key:
            vals.setdefault("target", num)
    if not vals:
        return ThermalThresholds()
    return ThermalThresholds.from_limits(
        slowdown_c=vals.get("slowdown", 88.0),
        shutdown_c=vals.get("shutdown", 93.0),
        target_c=vals.get("target", 83.0),
        source="nvidia-smi",
    )


def query_thermal_thresholds(
    *,
    pause_c: float | None = None,
    abort_c: float | None = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> ThermalThresholds:
    """Read hardware thermal thresholds from `nvidia-smi`, with safe Turing fallback."""
    if shutil.which("nvidia-smi") is not None or runner is not subprocess.run:
        try:
            r = runner(
                ["nvidia-smi", "-q", "-d", "TEMPERATURE"],
                capture_output=True,
                text=True,
                timeout=4.0,
            )
            if r.returncode == 0 and (r.stdout or "").strip():
                parsed = parse_smi_temperature_section(r.stdout)
                if pause_c is not None or abort_c is not None:
                    return ThermalThresholds.from_limits(
                        slowdown_c=parsed.slowdown_c,
                        shutdown_c=parsed.shutdown_c,
                        target_c=parsed.throttle_band_lo_c,
                        pause_c=pause_c,
                        abort_c=abort_c,
                        source=parsed.source,
                    )
                return parsed
        except (OSError, subprocess.SubprocessError):
            pass
    return ThermalThresholds.from_limits(
        pause_c=pause_c,
        abort_c=abort_c,
        source="default_turing_envelope",
    )


def parse_smi_telemetry_csv(line: str) -> GpuThermalReading | None:
    """Parse one CSV line from `query_gpu_telemetry`."""
    parts = [p.strip() for p in (line or "").strip().splitlines()[0].split(",")] if (line or "").strip() else []
    if not parts:
        return None
    temp = _float_or_none(parts[0])
    if temp is None:
        return None
    sm = _float_or_none(parts[1]) if len(parts) > 1 else None
    max_sm = _float_or_none(parts[2]) if len(parts) > 2 else None
    mem_clk = _float_or_none(parts[3]) if len(parts) > 3 else None
    pwr = _float_or_none(parts[4]) if len(parts) > 4 else None
    pwr_lim = _float_or_none(parts[5]) if len(parts) > 5 else None
    hw_thr = _active_flag(parts[6]) if len(parts) > 6 else False
    sw_thr = _active_flag(parts[7]) if len(parts) > 7 else False
    return GpuThermalReading(
        temp_c=temp,
        sm_clock_mhz=sm,
        max_sm_clock_mhz=max_sm,
        mem_clock_mhz=mem_clk,
        power_w=pwr,
        power_limit_w=pwr_lim,
        hw_thermal_slowdown=hw_thr,
        sw_thermal_slowdown=sw_thr,
    )


def query_gpu_telemetry(
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> GpuThermalReading | None:
    """Query live GPU temperature, SM/memory clocks, power, and thermal throttle flags via `nvidia-smi`."""
    if shutil.which("nvidia-smi") is None and runner is subprocess.run:
        return None
    fields = ",".join([
        "temperature.gpu",
        "clocks.current.graphics",
        "clocks.max.graphics",
        "clocks.current.memory",
        "power.draw",
        "power.limit",
        "clocks_throttle_reasons.hw_thermal_slowdown",
        "clocks_throttle_reasons.sw_thermal_slowdown",
    ])
    try:
        r = runner(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0 or not (r.stdout or "").strip():
        return None
    return parse_smi_telemetry_csv(r.stdout)


class ThermalGuard:
    """Enforces safe thermal envelope (< 80 °C, below 83–88 °C throttle band) and logs clock provenance."""

    def __init__(
        self,
        *,
        thresholds: ThermalThresholds | None = None,
        probe_fn: Callable[[], GpuThermalReading | None] = query_gpu_telemetry,
        sleep_fn: Callable[[float], None] = time.sleep,
        log_fn: Callable[[str], Any] | None = None,
        poll_interval_s: float = 2.0,
        max_cooldown_wait_s: float = 120.0,
        enabled: bool = True,
    ):
        self.thresholds = thresholds or query_thermal_thresholds()
        self.probe_fn = probe_fn
        self.sleep_fn = sleep_fn
        self.log_fn = log_fn or (lambda msg: None)
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self.max_cooldown_wait_s = max(0.1, float(max_cooldown_wait_s))
        self.enabled = enabled

        self.start_reading: GpuThermalReading | None = None
        self.last_reading: GpuThermalReading | None = None
        self.peak_temp_c: float | None = None
        self.min_sm_clock_mhz: float | None = None
        self.max_obs_sm_clock_mhz: float | None = None
        self.samples: int = 0
        self.cooldown_pauses: int = 0
        self.cooldown_seconds: float = 0.0
        self.throttle_events: int = 0
        self.alerts: list[str] = []

    def _record(self, r: GpuThermalReading) -> None:
        self.samples += 1
        if self.start_reading is None:
            self.start_reading = r
        self.last_reading = r
        self.peak_temp_c = r.temp_c if self.peak_temp_c is None else max(self.peak_temp_c, r.temp_c)
        if r.sm_clock_mhz is not None:
            self.min_sm_clock_mhz = (
                r.sm_clock_mhz if self.min_sm_clock_mhz is None else min(self.min_sm_clock_mhz, r.sm_clock_mhz)
            )
            self.max_obs_sm_clock_mhz = (
                r.sm_clock_mhz if self.max_obs_sm_clock_mhz is None else max(self.max_obs_sm_clock_mhz, r.sm_clock_mhz)
            )
        if r.throttled or r.temp_c >= self.thresholds.throttle_band_lo_c:
            self.throttle_events += 1

    def check(self, phase: str = "") -> GpuThermalReading | None:
        """Sample GPU telemetry; pause to cool if >= pause_c or throttled; abort fail-closed if >= abort_c
        or the temperature is unreadable (no training without a readable envelope)."""
        if not self.enabled:
            return None
        where = f" [{phase}]" if phase else ""
        r = self.probe_fn()
        if r is None:
            msg = f"GPU temperature unreadable{where}: failing closed"
            self.alerts.append(msg)
            self.log_fn(msg)
            raise ThermalAbortError(msg)
        self._record(r)
        th = self.thresholds

        if r.temp_c >= th.critical_alert_c:
            msg = f"CRITICAL GPU HEAT ALERT{where}: {r.temp_c:.1f} C >= {th.critical_alert_c:.1f} C"
            self.alerts.append(msg)
            self.log_fn(msg)
            raise ThermalAbortError(msg)

        if r.temp_c >= th.abort_c:
            msg = (
                f"GPU thermal abort{where}: {r.temp_c:.1f} C >= abort_c {th.abort_c:.1f} C "
                f"(throttle band {th.throttle_band_lo_c:.0f}-{th.throttle_band_hi_c:.0f} C)"
            )
            self.alerts.append(msg)
            self.log_fn(msg)
            raise ThermalAbortError(msg)

        if r.temp_c >= th.pause_c or r.throttled:
            self.cooldown_pauses += 1
            reason = "thermal slowdown active" if r.throttled else f"{r.temp_c:.1f} C >= pause_c {th.pause_c:.1f} C"
            self.log_fn(f"GPU cooldown pause #{self.cooldown_pauses}{where}: {reason}; waiting for <= {th.resume_c:.1f} C")
            waited = 0.0
            while True:
                if waited >= self.max_cooldown_wait_s:
                    msg = (
                        f"GPU failed to cool to <= {th.resume_c:.1f} C within {self.max_cooldown_wait_s:.1f}s "
                        f"(last={r.temp_c:.1f} C){where}"
                    )
                    self.alerts.append(msg)
                    self.log_fn(msg)
                    raise ThermalAbortError(msg)
                self.sleep_fn(self.poll_interval_s)
                waited += self.poll_interval_s
                self.cooldown_seconds += self.poll_interval_s
                nxt = self.probe_fn()
                if nxt is None:
                    msg = f"GPU temperature unreadable during cooldown{where}: failing closed"
                    self.alerts.append(msg)
                    self.log_fn(msg)
                    raise ThermalAbortError(msg)
                r = nxt
                self._record(r)
                if r.temp_c >= th.critical_alert_c or r.temp_c >= th.abort_c:
                    msg = f"GPU temperature climbed to {r.temp_c:.1f} C during cooldown{where}"
                    self.alerts.append(msg)
                    self.log_fn(msg)
                    raise ThermalAbortError(msg)
                if r.temp_c <= th.resume_c and not r.throttled:
                    self.log_fn(f"GPU cooled to {r.temp_c:.1f} C; resuming{where}")
                    break
        return r

    def provenance(self) -> dict[str, Any]:
        """Structured thermal & clock provenance for session manifests and benchmark reports."""
        if self.start_reading is None or self.last_reading is None:
            return {
                "available": False,
                "enabled": self.enabled,
                "thresholds": asdict(self.thresholds),
                "samples": 0,
            }
        drop_ratio = None
        if self.max_obs_sm_clock_mhz and self.min_sm_clock_mhz is not None and self.max_obs_sm_clock_mhz > 0:
            drop_ratio = round(1.0 - (self.min_sm_clock_mhz / self.max_obs_sm_clock_mhz), 4)
        return {
            "available": True,
            "enabled": self.enabled,
            "thresholds": asdict(self.thresholds),
            "samples": self.samples,
            "temp_c_start": self.start_reading.temp_c,
            "temp_c_peak": self.peak_temp_c,
            "temp_c_end": self.last_reading.temp_c,
            "sm_clock_mhz_start": self.start_reading.sm_clock_mhz,
            "sm_clock_mhz_min": self.min_sm_clock_mhz,
            "sm_clock_mhz_max": self.max_obs_sm_clock_mhz,
            "sm_clock_mhz_end": self.last_reading.sm_clock_mhz,
            "max_sm_clock_mhz": self.last_reading.max_sm_clock_mhz,
            "mem_clock_mhz_end": self.last_reading.mem_clock_mhz,
            "power_w_end": self.last_reading.power_w,
            "clock_drop_ratio": drop_ratio,
            "cooldown_pauses": self.cooldown_pauses,
            "cooldown_seconds": round(self.cooldown_seconds, 2),
            "throttle_events": self.throttle_events,
            "alerts": list(self.alerts),
        }
