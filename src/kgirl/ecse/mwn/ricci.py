from .graph import WeightedGraph


def edge_curvature(graph: WeightedGraph, source: str, target: str) -> float:
    outgoing = graph.neighbors(source)
    incoming = {node for node in graph.nodes if source in graph.neighbors(node)}
    target_outgoing = graph.neighbors(target)
    target_incoming = {node for node in graph.nodes if target in graph.neighbors(node)}
    common = len((outgoing | incoming) & (target_outgoing | target_incoming))
    degree = max(1, len(outgoing | incoming | target_outgoing | target_incoming))
    return max(-1.0, min(1.0, (2.0 * common / degree) - 1.0))


def all_edge_curvatures(graph: WeightedGraph) -> dict[tuple[str, str], float]:
    incoming = {node: set() for node in graph.nodes}
    for source, targets in graph.edges.items():
        for target in targets:
            incoming.setdefault(target, set()).add(source)
    result: dict[tuple[str, str], float] = {}
    for source, targets in graph.edges.items():
        source_context = set(targets) | incoming.get(source, set())
        for target in targets:
            target_context = graph.neighbors(target) | incoming.get(target, set())
            common = len(source_context & target_context)
            degree = max(1, len(source_context | target_context))
            result[(source, target)] = max(-1.0, min(1.0, (2.0 * common / degree) - 1.0))
    return result


def prune_low_curvature(graph: WeightedGraph, threshold: float) -> int:
    removed = 0
    for (source, target), curvature in tuple(all_edge_curvatures(graph).items()):
        if curvature < threshold:
            graph.remove_edge(source, target)
            removed += 1
    return removed
