"""VRAM/thermal arbitration for the dual-mind lanes on the 8 GB RTX 2080 SUPER host."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from kgirl.fboy import local_runtime as lr


def snapshot(
    *,
    gpu_probe: Callable[[], dict[str, Any]] | None = None,
    mem_probe: Callable[[], dict[str, Any]] | None = None,
    ollama_probe: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "gpu": (gpu_probe or lr.probe_gpu)(),
        "memory": (mem_probe or lr.probe_memory)(),
        "ollama": (ollama_probe or lr.probe_ollama)(),
    }


def judge_profile(
    snap: dict[str, Any],
    *,
    min_free_mib: float = 7600.0,
    alert_c: float = 95.0,
) -> dict[str, Any]:
    gpu = snap.get("gpu") or {}
    mem = snap.get("memory") or {}
    free = gpu.get("vram_free_mib")
    if gpu.get("ok") and float(gpu.get("temp_c", 0.0)) >= alert_c:
        return {"profile": "blocked", "reason": f"thermal alert: {gpu.get('temp_c')} C >= {alert_c} C", "vram_free_mib": free}
    if gpu.get("ok") and free is not None and float(free) >= min_free_mib:
        return {"profile": "gpu", "reason": f"{free} MiB VRAM free >= {min_free_mib} MiB required", "vram_free_mib": free}
    ram = mem.get("ram_available_gib")
    if ram is not None and float(ram) >= 40.0:
        why = "GPU probe failed" if not gpu.get("ok") else f"only {free} MiB VRAM free (< {min_free_mib})"
        return {"profile": "cpu", "reason": f"{why}; {ram} GiB RAM available", "vram_free_mib": free}
    return {"profile": "blocked", "reason": "insufficient VRAM and RAM for either profile", "vram_free_mib": free}


def pick_coder(snap: dict[str, Any], mode: str = "execution", override: str | None = None) -> dict[str, Any]:
    ollama = snap.get("ollama") or {}
    gpu = snap.get("gpu") or {}
    return lr.select_model_for_mode(
        mode,
        installed_models=[m["name"] for m in ollama.get("models") or ()],
        loaded_models=[m["name"] for m in ollama.get("loaded") or ()],
        vram_free_mib=gpu.get("vram_free_mib") if gpu.get("ok") else None,
        override_model=override,
    )


def service_ports(
    ports: Sequence[int] = (11434, 8091, 8092, 8093, 8765, 8770, 8795),
    *,
    probe: Callable[[int], bool] | None = None,
) -> dict[int, bool]:
    check = probe or lr.probe_tcp_port
    return {int(p): bool(check(int(p))) for p in ports}
