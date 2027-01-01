from dataclasses import dataclass, field


@dataclass
class WeightedGraph:
    edges: dict[str, dict[str, float]] = field(default_factory=dict)

    def add_edge(self, source: str, target: str, weight: float = 1.0) -> None:
        if not source or not target or weight <= 0.0:
            raise ValueError("edges require non-empty nodes and positive weights")
        self.edges.setdefault(source, {})[target] = float(weight)
        self.edges.setdefault(target, {})

    @property
    def nodes(self) -> set[str]:
        return set(self.edges)

    def neighbors(self, node: str) -> set[str]:
        return set(self.edges.get(node, {}))

    def weight(self, source: str, target: str) -> float:
        return self.edges.get(source, {}).get(target, 0.0)

    def remove_edge(self, source: str, target: str) -> None:
        self.edges.get(source, {}).pop(target, None)
