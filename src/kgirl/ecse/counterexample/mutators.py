from hashlib import sha256
from collections.abc import Mapping


def mutate(action: Mapping[str, object], seed: str, rate: float = 1.0) -> dict[str, object]:
    result = dict(action)
    digest = sha256(seed.encode()).digest()
    if rate > 0 and isinstance(result.get("priority"), (int, float)):
        result["priority"] = result["priority"] + (1 if digest[0] % 2 else -1)
    if rate > 0 and "before" in result and "after" in result:
        result["before"], result["after"] = result["after"], result["before"]
    return result
