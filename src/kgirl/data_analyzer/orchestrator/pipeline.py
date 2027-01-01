"""
Analysis result transformers for pipeline integration.

Converts data_analyzer outputs into formats consumable by
the broader kgirl system (embeddings, knowledge graph, cognitive context).
"""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from ..models.schemas import (
    StatisticsResult,
    CorrelationResult,
    AnomalyResult,
    InsightInfo,
)

logger = logging.getLogger(__name__)


class AnalysisResultTransformer:
    """Transform analysis results into pipeline-compatible formats."""

    @staticmethod
    def insights_to_embedding_text(insights: List[InsightInfo]) -> List[str]:
        """Convert insights into text chunks suitable for embedding.

        Each insight becomes a text string that can be embedded via
        MasterDataFlowOrchestrator.flow_embedding_to_storage().

        Returns:
            List of text strings, one per insight.
        """
        texts = []
        for insight in insights:
            parts = [
                f"[{insight.severity.upper()}] {insight.title}",
                insight.description,
            ]
            if insight.details:
                detail_str = "; ".join(
                    f"{k}: {v}" for k, v in insight.details.items()
                    if not isinstance(v, (dict, list))
                )
                if detail_str:
                    parts.append(f"Details: {detail_str}")
            texts.append(" | ".join(parts))
        return texts

    @staticmethod
    def correlations_to_graph_edges(
        correlations: List[CorrelationResult],
        min_strength: float = 0.3,
    ) -> List[Dict[str, Any]]:
        """Convert correlations into knowledge graph edges.

        Each strong correlation becomes an edge connecting two column nodes.

        Returns:
            List of edge dicts with source, target, weight, metadata.
        """
        edges = []
        for corr in correlations:
            strength = abs(corr.pearson) if corr.pearson is not None else 0.0
            if strength < min_strength:
                continue
            edge = {
                "source": f"column:{corr.column1}",
                "target": f"column:{corr.column2}",
                "relation": "correlated_with",
                "weight": strength,
                "metadata": {
                    "pearson": corr.pearson,
                    "spearman": corr.spearman,
                    "p_value": corr.p_value,
                    "direction": "positive" if (corr.pearson or 0) > 0 else "negative",
                },
            }
            edges.append(edge)
        return edges

    @staticmethod
    def anomalies_to_graph_nodes(
        anomalies: List[AnomalyResult],
        dataset_name: str = "dataset",
    ) -> List[Dict[str, Any]]:
        """Convert anomalies into knowledge graph nodes.

        Each anomaly becomes a node linked to its column and dataset.

        Returns:
            List of node dicts with id, type, properties.
        """
        nodes = []
        seen = set()
        for anomaly in anomalies:
            node_id = f"anomaly:{dataset_name}:{anomaly.column}:{anomaly.row_index}"
            if node_id in seen:
                continue
            seen.add(node_id)
            nodes.append({
                "id": node_id,
                "type": "anomaly",
                "properties": {
                    "dataset": dataset_name,
                    "column": anomaly.column,
                    "row_index": anomaly.row_index,
                    "value": anomaly.value,
                    "score": anomaly.score,
                    "method": anomaly.method,
                    "threshold": anomaly.threshold,
                },
            })
        return nodes

    @staticmethod
    def statistics_to_embedding_text(stats: List[StatisticsResult]) -> List[str]:
        """Convert statistics into text for embedding."""
        texts = []
        for s in stats:
            parts = [f"Column '{s.column}' ({s.dtype}): {s.count} values"]
            if s.mean is not None:
                parts.append(
                    f"mean={s.mean:.4g}, std={s.std:.4g}, "
                    f"range=[{s.min:.4g}, {s.max:.4g}]"
                )
            if s.skewness is not None:
                parts.append(f"skewness={s.skewness:.4g}, kurtosis={s.kurtosis:.4g}")
            if s.mode is not None:
                parts.append(f"mode={s.mode}")
            if s.null_count > 0:
                parts.append(f"{s.null_count} nulls")
            texts.append(", ".join(parts))
        return texts

    @staticmethod
    def analysis_to_cognitive_context(
        stats: Optional[List[StatisticsResult]] = None,
        correlations: Optional[List[CorrelationResult]] = None,
        anomalies: Optional[List[AnomalyResult]] = None,
        insights: Optional[List[InsightInfo]] = None,
        dataset_name: str = "dataset",
    ) -> Dict[str, Any]:
        """Package analysis results as cognitive processing context.

        Returns a dict suitable for feeding into the cognitive orchestrator
        as additional context for reasoning about the dataset.
        """
        context = {
            "source": "data_analyzer",
            "dataset": dataset_name,
            "components": {},
        }

        if stats:
            context["components"]["statistics"] = {
                "column_count": len(stats),
                "numeric_columns": [s.column for s in stats if s.mean is not None],
                "categorical_columns": [s.column for s in stats if s.mode is not None],
                "summary": [s.to_dict() for s in stats[:10]],
            }

        if correlations:
            strong = [c for c in correlations if abs(c.pearson or 0) >= 0.7]
            context["components"]["correlations"] = {
                "total_pairs": len(correlations),
                "strong_correlations": len(strong),
                "strongest": [c.to_dict() for c in sorted(
                    correlations,
                    key=lambda x: abs(x.pearson or 0),
                    reverse=True,
                )[:5]],
            }

        if anomalies:
            affected_cols = list({a.column for a in anomalies})
            context["components"]["anomalies"] = {
                "total_anomalies": len(anomalies),
                "affected_columns": affected_cols,
                "sample": [a.to_dict() for a in anomalies[:10]],
            }

        if insights:
            context["components"]["insights"] = {
                "total": len(insights),
                "by_severity": _count_by(insights, "severity"),
                "by_type": _count_by(insights, "insight_type"),
                "critical": [i.to_dict() for i in insights if i.severity == "critical"],
                "warnings": [i.to_dict() for i in insights if i.severity == "warning"],
            }

        return context


def _count_by(items: list, attr: str) -> Dict[str, int]:
    """Count items by an attribute value."""
    counts: Dict[str, int] = {}
    for item in items:
        key = getattr(item, attr, "unknown")
        counts[key] = counts.get(key, 0) + 1
    return counts
