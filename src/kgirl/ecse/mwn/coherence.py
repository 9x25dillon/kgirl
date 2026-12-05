from dataclasses import dataclass, field

from .graph import WeightedGraph
from .ricci import all_edge_curvatures


@dataclass(frozen=True)
class CoherenceSignal:
    ricci_per_edge: dict[tuple[str, str], float]
    cycle_frustration: float
    lambda_min: float
    drift_alerts: list[str] = field(default_factory=list)


def cycle_frustration(graph: WeightedGraph, max_cycle_length: int = 6) -> float:
    cycles = 0
    frustrated = 0
    for start in graph.nodes:
        stack: list[tuple[str, tuple[str, ...], float]] = [(start, (start,), 1.0)]
        while stack:
            node, path, product = stack.pop()
            if len(path) > max_cycle_length:
                continue
            for nxt, weight in graph.edges.get(node, {}).items():
                if nxt == start and len(path) > 1:
                    cycles += 1
                    if product * weight < 0.5:
                        frustrated += 1
                elif nxt not in path:
                    stack.append((nxt, path + (nxt,), product * weight))
    return frustrated / cycles if cycles else 0.0


def audit(graph: WeightedGraph, previous_lambda: float | None = None) -> CoherenceSignal:
    curvatures = all_edge_curvatures(graph)
    degrees = [sum(graph.edges[node].values()) for node in graph.nodes]
    lambda_min = min(degrees) if degrees else 0.0
    alerts: list[str] = []
    if previous_lambda is not None and abs(lambda_min - previous_lambda) > max(1.0, abs(previous_lambda) * .25):
        alerts.append("supra-laplacian drift")
    if curvatures and sum(curvatures.values()) / len(curvatures) < -0.25:
        alerts.append("negative Ricci drift")
    frustration = cycle_frustration(graph)
    if frustration > 0.15:
        alerts.append("cycle frustration")
    return CoherenceSignal(curvatures, frustration, lambda_min, alerts)
