"""
Data models for the analyzer.
"""

from .dataset import Dataset, DatasetColumn, AnalysisResult, Insight, get_engine, init_db
from .schemas import (
    ColumnInfo,
    DatasetInfo,
    StatisticsResult,
    CorrelationResult,
    AnomalyResult,
    ParsedQuery,
    InsightInfo,
)

__all__ = [
    # SQLModel tables
    "Dataset",
    "DatasetColumn",
    "AnalysisResult",
    "Insight",
    "get_engine",
    "init_db",
    # Dataclasses
    "ColumnInfo",
    "DatasetInfo",
    "StatisticsResult",
    "CorrelationResult",
    "AnomalyResult",
    "ParsedQuery",
    "InsightInfo",
]
