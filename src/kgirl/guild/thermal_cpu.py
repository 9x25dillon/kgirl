from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import time

@dataclass(frozen=True)
class ThermalReading:
    celsius: float | None
    available: bool
    reason: str = ""

def read_cpu_temperature() -> ThermalReading:
    values = []
    for path in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            raw = float(path.read_text().strip())
            if raw > 1000: raw /= 1000
            if 0 < raw < 150: values.append(raw)
        except (OSError, ValueError):
            continue
    if not values: return ThermalReading(None, False, "no readable coretemp")
    return ThermalReading(max(values), True)

@dataclass
class CpuThermalGuard:
    pause_c: float = 80.0
    resume_c: float = 72.0
    stop_c: float = 88.0
    poll_s: float = 1.0
    def state(self) -> str:
        r = read_cpu_temperature()
        if not r.available: return "abort"
        if r.celsius >= self.stop_c: return "stop"
        if r.celsius >= self.pause_c: return "pause"
        if r.celsius <= self.resume_c: return "run"
        return "hold"
    def wait_until_safe(self, timeout_s: float = 30.0) -> str:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            state = self.state()
            if state in {"run", "hold"}: return state
            if state == "abort": return state
            time.sleep(self.poll_s)
        return "abort"
