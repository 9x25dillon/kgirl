"""
Data Analyzer Orchestrator adapter.

Follows the MasterDataFlowOrchestrator pattern but plugs in as a
component rather than a replacement. Provides flow methods that
connect analysis results to the broader kgirl pipeline.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..config import AnalyzerConfig, get_config
from ..analysis import (
    StatisticalEngine,
    CorrelationEngine,
    AnomalyDetector,
    TimeSeriesAnalyzer,
    PatternEngine,
)
from ..insights import generate_insights
from ..models.schemas import (
    StatisticsResult,
    CorrelationResult,
    AnomalyResult,
    InsightInfo,
)
from .pipeline import AnalysisResultTransformer

logger = logging.getLogger(__name__)


@dataclass
class AnalyzerMetrics:
    """Metrics for analyzer orchestrator operations."""
    total_flows: int = 0
    successful_flows: int = 0
    failed_flows: int = 0
    avg_flow_time: float = 0.0
    flows_by_type: Dict[str, int] = field(default_factory=dict)
    datasets_analyzed: int = 0


class DataAnalyzerOrchestrator:
    """Orchestrator that connects data_analyzer to the kgirl pipeline.

    Follows the same pattern as MasterDataFlowOrchestrator:
    - flow_* methods for data pipelines
    - get_status() / get_metrics() for introspection
    - Async-first design
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.metrics = AnalyzerMetrics()
        self.analyzer_config = get_config()

        # Engines
        self._stats_engine = StatisticalEngine()
        self._corr_engine = CorrelationEngine()
        self._anomaly_detector = AnomalyDetector()
        self._timeseries = TimeSeriesAnalyzer()
        self._pattern_engine = PatternEngine()
        self._transformer = AnalysisResultTransformer()

        # Cache of latest analysis results per dataset
        self._results_cache: Dict[str, Dict[str, Any]] = {}

        logger.info("DataAnalyzerOrchestrator initialized")

    def _track_flow(self, flow_type: str, success: bool, duration: float):
        """Track flow metrics."""
        self.metrics.total_flows += 1
        if success:
            self.metrics.successful_flows += 1
        else:
            self.metrics.failed_flows += 1
        self.metrics.flows_by_type[flow_type] = (
            self.metrics.flows_by_type.get(flow_type, 0) + 1
        )
        # Running average
        n = self.metrics.total_flows
        self.metrics.avg_flow_time = (
            self.metrics.avg_flow_time * (n - 1) + duration
        ) / n

    async def flow_analyze_dataset(
        self,
        df: pd.DataFrame,
        dataset_name: str = "dataset",
        correlation_threshold: float = 0.5,
        anomaly_method: str = "zscore",
        anomaly_threshold: float = 3.0,
    ) -> Dict[str, Any]:
        """Full analysis pipeline for a dataset.

        Runs statistics, correlations, anomaly detection, and insight generation.

        Returns:
            Dict with keys: statistics, correlations, anomalies, insights, summary
        """
        start = time.time()
        try:
            # Run all analysis
            stats = self._stats_engine.descriptive_stats(df)
            summary = self._stats_engine.summary_statistics(df)
            correlations = self._corr_engine.pairwise_correlations(
                df, threshold=correlation_threshold
            )
            anomalies = self._anomaly_detector.detect(
                df, method=anomaly_method, threshold=anomaly_threshold
            )
            anomaly_summary = self._anomaly_detector.summary(anomalies, df)
            insights = generate_insights(df)

            results = {
                "dataset_name": dataset_name,
                "statistics": stats,
                "summary": summary,
                "correlations": correlations,
                "anomalies": anomalies,
                "anomaly_summary": anomaly_summary,
                "insights": insights,
            }

            self._results_cache[dataset_name] = results
            self.metrics.datasets_analyzed += 1
            self._track_flow("analyze_dataset", True, time.time() - start)
            return results

        except Exception as e:
            self._track_flow("analyze_dataset", False, time.time() - start)
            logger.error(f"Analysis flow failed: {e}")
            raise

    async def flow_analysis_to_embeddings(
        self,
        dataset_name: str = "dataset",
        results: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Transform analysis results into embedding texts.

        These texts can be fed to MasterDataFlowOrchestrator.flow_embedding_to_storage().

        Returns:
            List of text strings ready for embedding.
        """
        start = time.time()
        try:
            r = results or self._results_cache.get(dataset_name)
            if r is None:
                raise ValueError(f"No analysis results for '{dataset_name}'. Run flow_analyze_dataset first.")

            texts = []
            if "statistics" in r:
                texts.extend(self._transformer.statistics_to_embedding_text(r["statistics"]))
            if "insights" in r:
                texts.extend(self._transformer.insights_to_embedding_text(r["insights"]))

            self._track_flow("analysis_to_embeddings", True, time.time() - start)
            return texts

        except Exception as e:
            self._track_flow("analysis_to_embeddings", False, time.time() - start)
            logger.error(f"Embedding flow failed: {e}")
            raise

    async def flow_analysis_to_knowledge_graph(
        self,
        dataset_name: str = "dataset",
        results: Optional[Dict[str, Any]] = None,
        min_correlation: float = 0.3,
    ) -> Dict[str, Any]:
        """Transform analysis results into knowledge graph components.

        Returns:
            Dict with 'nodes' and 'edges' for graph construction.
        """
        start = time.time()
        try:
            r = results or self._results_cache.get(dataset_name)
            if r is None:
                raise ValueError(f"No analysis results for '{dataset_name}'.")

            edges = []
            nodes = []

            if "correlations" in r:
                edges = self._transformer.correlations_to_graph_edges(
                    r["correlations"], min_strength=min_correlation
                )

            if "anomalies" in r:
                nodes = self._transformer.anomalies_to_graph_nodes(
                    r["anomalies"], dataset_name=dataset_name
                )

            graph_data = {"nodes": nodes, "edges": edges}
            self._track_flow("analysis_to_knowledge_graph", True, time.time() - start)
            return graph_data

        except Exception as e:
            self._track_flow("analysis_to_knowledge_graph", False, time.time() - start)
            logger.error(f"Knowledge graph flow failed: {e}")
            raise

    def get_status(self) -> Dict[str, Any]:
        """Get orchestrator status."""
        return {
            "status": "active",
            "datasets_analyzed": self.metrics.datasets_analyzed,
            "cached_datasets": list(self._results_cache.keys()),
            "total_flows": self.metrics.total_flows,
            "success_rate": (
                self.metrics.successful_flows / self.metrics.total_flows
                if self.metrics.total_flows > 0 else 1.0
            ),
        }

    def get_metrics(self) -> Dict[str, Any]:
        """Get detailed metrics."""
        return {
            "total_flows": self.metrics.total_flows,
            "successful_flows": self.metrics.successful_flows,
            "failed_flows": self.metrics.failed_flows,
            "avg_flow_time": self.metrics.avg_flow_time,
            "flows_by_type": self.metrics.flows_by_type,
            "datasets_analyzed": self.metrics.datasets_analyzed,
        }
