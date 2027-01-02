"""
Analysis engines for statistical, correlation, anomaly, and pattern analysis.
"""

from .statistical import StatisticalEngine, compute_stats
from .correlation import CorrelationEngine, compute_correlations
from .anomaly import AnomalyDetector, detect_anomalies
from .timeseries import TimeSeriesAnalyzer, analyze_trends
from .patterns import PatternEngine, discover_patterns

__all__ = [
    "StatisticalEngine",
    "compute_stats",
    "CorrelationEngine",
    "compute_correlations",
    "AnomalyDetector",
    "detect_anomalies",
    "TimeSeriesAnalyzer",
    "analyze_trends",
    "PatternEngine",
    "discover_patterns",
]
