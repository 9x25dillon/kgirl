from dataclasses import dataclass, field
from time import monotonic


@dataclass
class VirtualBond:
    bond_id: str
    operator: str
    records: list[dict[str, object]] = field(default_factory=list)

    def append(self, record: dict[str, object]) -> None:
        self.records.append({"t": monotonic(), **record})


class VirtualBondStore:
    def __init__(self, cap: int = 80) -> None:
        self.cap = cap
        self._bonds: dict[str, VirtualBond] = {}

    def attach(self, bond_id: str, operator: str) -> VirtualBond:
        if len(self._bonds) >= self.cap and bond_id not in self._bonds:
            raise RuntimeError("virtual bond cap reached")
        bond = self._bonds.setdefault(bond_id, VirtualBond(bond_id, operator))
        return bond

    def get(self, bond_id: str) -> VirtualBond | None:
        return self._bonds.get(bond_id)

    def audit(self) -> dict[str, int]:
        return {key: len(value.records) for key, value in self._bonds.items()}
