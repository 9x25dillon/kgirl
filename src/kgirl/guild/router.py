from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, TimeoutError

from .experts import BetaExpert
from .features import extract


class GuildRouter:
    LANES = ("router", "next_op", "rerank", "review_prior")
    INCUMBENT = "kgirl-agent-b0"

    def __init__(self, timeout_ms: float = 20.0):
        self.experts = {lane: BetaExpert(lane) for lane in self.LANES}
        # Leave a small scheduling margin so the public deadline includes return overhead.
        self.timeout_s = max(0.001, (float(timeout_ms) - 2.0) / 1000.0)
        self._workers = ThreadPoolExecutor(max_workers=len(self.LANES),
                                           thread_name_prefix="guild-expert")

    def _fallback(self, lane: str, reason: str) -> dict:
        return {"lane": lane, "incumbent": self.INCUMBENT,
                "prediction": 0.5, "abstain": True, "reason": reason,
                "observations": 0}

    def resolve(self, lane: str, text: str, operation: str = "") -> dict:
        if lane not in self.experts:
            raise ValueError(lane)
        features = extract(text, operation)
        future = self._workers.submit(self.experts[lane].resolve, features)
        try:
            result = future.result(timeout=self.timeout_s)
        except TimeoutError:
            future.cancel()
            return self._fallback(lane, "timeout")
        except Exception:
            future.cancel()
            return self._fallback(lane, "expert_error")
        result = dict(result)
        result.update({"lane": lane, "incumbent": self.INCUMBENT})
        return result

    def close(self) -> None:
        self._workers.shutdown(wait=False, cancel_futures=True)

    def __del__(self):
        workers = getattr(self, "_workers", None)
        if workers is not None:
            workers.shutdown(wait=False, cancel_futures=True)
