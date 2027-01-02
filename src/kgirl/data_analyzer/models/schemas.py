"""
Dataclasses for internal use in the analyzer.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime


@dataclass
class ColumnInfo:
    """Information about a single column."""
    name: str
    dtype: str
    nullable: bool = True
    unique_count: int = 0
    null_count: int = 0
    sample_values: List[Any] = field(default_factory=list)

    # For numeric columns
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    mean_value: Optional[float] = None
    std_value: Optional[float] = None
    median_value: Optional[float] = None

    # For categorical columns
    top_values: Optional[Dict[str, int]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "dtype": self.dtype,
            "nullable": self.nullable,
            "unique_count": self.unique_count,
            "null_count": self.null_count,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "mean_value": self.mean_value,
            "std_value": self.std_value,
            "median_value": self.median_value,
            "top_values": self.top_values,
        }


@dataclass
class DatasetInfo:
    """Summary information about a dataset."""
    name: str
    dataset_id: str
    source_path: str
    source_type: str
    row_count: int
    column_count: int
    columns: List[ColumnInfo]
    memory_usage_bytes: int = 0
    created_at: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "dataset_id": self.dataset_id,
            "source_path": self.source_path,
            "source_type": self.source_type,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "columns": [col.to_dict() for col in self.columns],
            "memory_usage_bytes": self.memory_usage_bytes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


@dataclass
class StatisticsResult:
    """Result of statistical analysis."""
    column: str
    count: int
    null_count: int
    unique_count: int
    dtype: str

    # Numeric stats
    mean: Optional[float] = None
    std: Optional[float] = None
    min: Optional[float] = None
    max: Optional[float] = None
    median: Optional[float] = None
    q25: Optional[float] = None
    q75: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None

    # Categorical stats
    mode: Optional[str] = None
    top_values: Optional[Dict[str, int]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "column": self.column,
            "count": self.count,
            "null_count": self.null_count,
            "unique_count": self.unique_count,
            "dtype": self.dtype,
        }
        if self.mean is not None:
            result.update({
                "mean": self.mean,
                "std": self.std,
                "min": self.min,
                "max": self.max,
                "median": self.median,
                "q25": self.q25,
                "q75": self.q75,
                "skewness": self.skewness,
                "kurtosis": self.kurtosis,
            })
        if self.mode is not None:
            result["mode"] = self.mode
        if self.top_values is not None:
            result["top_values"] = self.top_values
        return result


@dataclass
class CorrelationResult:
    """Result of correlation analysis."""
    column1: str
    column2: str
    pearson: Optional[float] = None
    spearman: Optional[float] = None
    p_value: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "column1": self.column1,
            "column2": self.column2,
            "pearson": self.pearson,
            "spearman": self.spearman,
            "p_value": self.p_value,
        }


@dataclass
class AnomalyResult:
    """Result of anomaly detection."""
    row_index: int
    column: str
    value: Any
    score: float
    method: str
    threshold: float

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "row_index": self.row_index,
            "column": self.column,
            "value": self.value,
            "score": self.score,
            "method": self.method,
            "threshold": self.threshold,
        }


@dataclass
class ParsedQuery:
    """Parsed natural language query."""
    original_query: str
    intent: str  # summary, correlation, distribution, anomaly, trend, compare, filter
    columns: List[str] = field(default_factory=list)
    filters: Dict[str, Any] = field(default_factory=dict)
    aggregations: List[str] = field(default_factory=list)
    time_column: Optional[str] = None
    group_by: Optional[str] = None
    limit: Optional[int] = None
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "original_query": self.original_query,
            "intent": self.intent,
            "columns": self.columns,
            "filters": self.filters,
            "aggregations": self.aggregations,
            "time_column": self.time_column,
            "group_by": self.group_by,
            "limit": self.limit,
            "confidence": self.confidence,
        }


@dataclass
class InsightInfo:
    """Information about a generated insight."""
    insight_type: str
    title: str
    description: str
    severity: str = "info"  # info, warning, critical
    confidence: float = 1.0
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "insight_type": self.insight_type,
            "title": self.title,
            "description": self.description,
            "severity": self.severity,
            "confidence": self.confidence,
            "details": self.details,
        }


@dataclass
class ChartSpec:
    """Specification for a chart to generate."""
    chart_type: str  # histogram, box_plot, violin_plot, correlation_heatmap, anomaly_scatter, timeseries, cluster_scatter, dashboard
    columns: List[str] = field(default_factory=list)
    title: Optional[str] = None
    output_format: str = "png"  # png, svg, html
    output_path: Optional[str] = None
    options: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "chart_type": self.chart_type,
            "columns": self.columns,
            "title": self.title,
            "output_format": self.output_format,
            "output_path": self.output_path,
            "options": self.options,
        }


@dataclass
class StreamingEvent:
    """Event emitted by the streaming system."""
    event_type: str  # file_changed, analysis_update, status, error
    timestamp: float = 0.0
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "event_type": self.event_type,
            "timestamp": self.timestamp,
            "data": self.data,
        }
