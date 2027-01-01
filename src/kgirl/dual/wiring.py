"""Opt-in Hermes wiring for the dual-mind lanes.

Router roles are fixed (scout/smith/jev/chat/build); wiring hot-swaps existing roles only.
Judge takes over scout (local Qwen4 replaces the cloud summary backend). Mind A's TA-ULS
specialist on jev is opt-in: prepending it makes every jev call try the evolved model first,
so callers that want the measured tiered path should use temper's tauls-jev backend instead.
"""

from __future__ import annotations

from .config import DualConfig
from .judge import JudgeServer
from .mind_a import MindA


def wire_judge(router, cfg: DualConfig, *, role: str = "scout", prepend: bool = True) -> list[str]:
    return router.set_role(role, JudgeServer(cfg).backend(), prepend=prepend, situation="dual-judge")


def wire_mind_a(router, mind_a: MindA, *, role: str = "jev", prepend: bool = True) -> list[str]:
    return router.set_role(role, mind_a.backend(), prepend=prepend, situation="dual-mind-a")
