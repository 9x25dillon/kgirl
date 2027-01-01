"""
Incremental analyzer that tracks previous results and computes deltas.
"""

import logging
import time
from typing import Any, Dict, List, Optional

import pandas as pd

from ..analysis import StatisticalEngine, CorrelationEngine, AnomalyDetector
from ..insights import generate_insights
from ..models.schemas import StatisticsResult, CorrelationResult, AnomalyResult, InsightInfo

logger = logging.getLogger(__name__)


class IncrementalAnalyzer:
    """Re-analyze data and compute deltas from previous results."""

    def __init__(self):
        self._stats_engine = StatisticalEngine()
        self._corr_engine = CorrelationEngine()
        self._anomaly_detector = AnomalyDetector()
        self._previous: Optional[Dict[str, Any]] = None
        self._analysis_count = 0

    def analyze(
        self,
        df: pd.DataFrame,
        correlation_threshold: float = 0.5,
        anomaly_threshold: float = 3.0,
    ) -> Dict[str, Any]:
        """Run full analysis and compute deltas from previous run.

        Returns:
            Dict with current results and deltas from previous analysis.
        """
        start = time.time()

        stats = self._stats_engine.descriptive_stats(df)
        correlations = self._corr_engine.pairwise_correlations(
            df, threshold=correlation_threshold
        )
        anomalies = self._anomaly_detector.detect(df, threshold=anomaly_threshold)
        insights = generate_insights(df)

        current = {
            "timestamp": time.time(),
            "row_count": len(df),
            "column_count": len(df.columns),
            "statistics": stats,
            "correlations": correlations,
            "anomalies": anomalies,
            "insights": insights,
            "analysis_time": time.time() - start,
        }

        deltas = self._compute_deltas(current) if self._previous else None
        self._previous = current
        self._analysis_count += 1

        result = {
            "current": current,
            "deltas": deltas,
            "analysis_number": self._analysis_count,
            "is_first": deltas is None,
        }

        return result

    def _compute_deltas(self, current: Dict[str, Any]) -> Dict[str, Any]:
        """Compute differences between current and previous analysis."""
        prev = self._previous
        deltas: Dict[str, Any] = {}

        # Row count change
        deltas["row_count_change"] = current["row_count"] - prev["row_count"]

        # Statistic deltas
        deltas["statistics"] = self._stats_deltas(
            prev["statistics"], current["statistics"]
        )

        # Anomaly deltas
        prev_anomaly_count = len(prev["anomalies"])
        curr_anomaly_count = len(current["anomalies"])
        deltas["anomaly_count_change"] = curr_anomaly_count - prev_anomaly_count

        # New anomaly columns
        prev_cols = {a.column for a in prev["anomalies"]}
        curr_cols = {a.column for a in current["anomalies"]}
        deltas["new_anomaly_columns"] = list(curr_cols - prev_cols)
        deltas["resolved_anomaly_columns"] = list(prev_cols - curr_cols)

        # Insight deltas
        prev_insight_types = {i.insight_type for i in prev["insights"]}
        curr_insight_types = {i.insight_type for i in current["insights"]}
        deltas["new_insight_types"] = list(curr_insight_types - prev_insight_types)
        deltas["insight_count_change"] = len(current["insights"]) - len(prev["insights"])

        # Correlation changes
        deltas["correlation_count_change"] = (
            len(current["correlations"]) - len(prev["correlations"])
        )

        return deltas

    def _stats_deltas(
        self,
        prev_stats: List[StatisticsResult],
        curr_stats: List[StatisticsResult],
    ) -> Dict[str, Any]:
        """Compute per-column statistic changes."""
        prev_by_col = {s.column: s for s in prev_stats}
        changes = {}

        for s in curr_stats:
            if s.column in prev_by_col:
                old = prev_by_col[s.column]
                col_delta = {}
                if s.mean is not None and old.mean is not None:
                    col_delta["mean_change"] = s.mean - old.mean
                if s.std is not None and old.std is not None:
                    col_delta["std_change"] = s.std - old.std
                col_delta["count_change"] = s.count - old.count
                col_delta["null_change"] = s.null_count - old.null_count
                if col_delta:
                    changes[s.column] = col_delta

        return changes

    @property
    def has_previous(self) -> bool:
        return self._previous is not None

    @property
    def analysis_count(self) -> int:
        return self._analysis_count
