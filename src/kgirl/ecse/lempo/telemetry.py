from .bonds import VirtualBondStore


def record(store: VirtualBondStore, bond_id: str, event: str, **values: object) -> None:
    store.attach(bond_id, "telemetry").append({"event": event, **values})
