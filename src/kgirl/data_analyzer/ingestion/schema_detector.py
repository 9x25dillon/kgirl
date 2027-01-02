"""
Schema detection for automatically inferring column types and metadata.
"""

from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

from ..models.schemas import ColumnInfo


class SchemaDetector:
    """Detects and analyzes schema of DataFrames."""

    # Type categories
    NUMERIC_TYPES = ["int64", "int32", "float64", "float32", "int", "float"]
    DATETIME_TYPES = ["datetime64[ns]", "datetime64"]
    CATEGORICAL_THRESHOLD = 0.05  # If unique values < 5% of rows, consider categorical

    def __init__(self, sample_size: int = 5):
        """
        Initialize schema detector.

        Args:
            sample_size: Number of sample values to store for each column
        """
        self.sample_size = sample_size

    def detect(self, df: pd.DataFrame) -> List[ColumnInfo]:
        """
        Detect schema for all columns in a DataFrame.

        Args:
            df: DataFrame to analyze

        Returns:
            List of ColumnInfo objects
        """
        columns = []
        for col in df.columns:
            col_info = self._analyze_column(df, col)
            columns.append(col_info)
        return columns

    def _analyze_column(self, df: pd.DataFrame, column: str) -> ColumnInfo:
        """Analyze a single column."""
        series = df[column]
        dtype = str(series.dtype)

        # Basic counts
        count = len(series)
        null_count = series.isna().sum()
        unique_count = series.nunique()

        # Sample values (non-null)
        non_null = series.dropna()
        sample_values = non_null.head(self.sample_size).tolist() if len(non_null) > 0 else []

        col_info = ColumnInfo(
            name=column,
            dtype=dtype,
            nullable=null_count > 0,
            unique_count=unique_count,
            null_count=null_count,
            sample_values=sample_values,
        )

        # Numeric analysis
        if self._is_numeric(dtype):
            col_info = self._analyze_numeric(series, col_info)

        # Categorical analysis
        elif self._is_categorical(series, count, unique_count):
            col_info = self._analyze_categorical(series, col_info)

        # Datetime analysis
        elif self._is_datetime(dtype):
            col_info = self._analyze_datetime(series, col_info)

        return col_info

    def _is_numeric(self, dtype: str) -> bool:
        """Check if dtype is numeric."""
        return any(t in dtype.lower() for t in ["int", "float", "numeric"])

    def _is_datetime(self, dtype: str) -> bool:
        """Check if dtype is datetime."""
        return "datetime" in dtype.lower()

    def _is_categorical(self, series: pd.Series, count: int, unique_count: int) -> bool:
        """Check if series should be treated as categorical."""
        if count == 0:
            return False
        # String type with few unique values
        if str(series.dtype) in ("object", "str") and unique_count / count < self.CATEGORICAL_THRESHOLD:
            return True
        # Explicit category type
        if str(series.dtype) == "category":
            return True
        return False

    def _analyze_numeric(self, series: pd.Series, col_info: ColumnInfo) -> ColumnInfo:
        """Add numeric statistics to column info."""
        non_null = series.dropna()
        if len(non_null) == 0:
            return col_info

        col_info.min_value = float(non_null.min())
        col_info.max_value = float(non_null.max())
        col_info.mean_value = float(non_null.mean())
        col_info.std_value = float(non_null.std()) if len(non_null) > 1 else 0.0
        col_info.median_value = float(non_null.median())

        return col_info

    def _analyze_categorical(self, series: pd.Series, col_info: ColumnInfo) -> ColumnInfo:
        """Add categorical statistics to column info."""
        value_counts = series.value_counts().head(10)
        col_info.top_values = value_counts.to_dict()
        return col_info

    def _analyze_datetime(self, series: pd.Series, col_info: ColumnInfo) -> ColumnInfo:
        """Add datetime statistics to column info."""
        non_null = series.dropna()
        if len(non_null) > 0:
            col_info.min_value = str(non_null.min())
            col_info.max_value = str(non_null.max())
        return col_info

    def infer_semantic_type(self, col_info: ColumnInfo) -> str:
        """
        Infer semantic type of a column based on name and values.

        Returns one of: id, name, date, timestamp, amount, count, percentage,
                       category, text, email, url, phone, address, unknown
        """
        name_lower = col_info.name.lower()

        # ID fields
        if any(x in name_lower for x in ["_id", "id_", "uuid", "guid"]) or name_lower == "id":
            return "id"

        # Date/time fields
        if any(x in name_lower for x in ["date", "time", "created", "updated", "timestamp"]):
            return "timestamp" if "time" in name_lower else "date"

        # Name fields
        if any(x in name_lower for x in ["name", "title", "label"]):
            return "name"

        # Amount/monetary
        if any(x in name_lower for x in ["price", "cost", "amount", "total", "sum", "revenue", "salary"]):
            return "amount"

        # Count fields
        if any(x in name_lower for x in ["count", "num", "quantity", "qty"]):
            return "count"

        # Percentage
        if any(x in name_lower for x in ["percent", "pct", "rate", "ratio"]):
            return "percentage"

        # Category
        if col_info.top_values and col_info.unique_count < 50:
            return "category"

        # Text
        if col_info.dtype in ("object", "str") and col_info.unique_count > 100:
            return "text"

        return "unknown"


def detect_schema(df: pd.DataFrame) -> List[ColumnInfo]:
    """
    Convenience function to detect schema.

    Args:
        df: DataFrame to analyze

    Returns:
        List of ColumnInfo objects
    """
    detector = SchemaDetector()
    return detector.detect(df)


def infer_time_column(df: pd.DataFrame) -> Optional[str]:
    """
    Try to infer which column contains time/date information.

    Args:
        df: DataFrame to analyze

    Returns:
        Column name or None if not found
    """
    # Check for datetime columns
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # Check column names
    time_keywords = ["date", "time", "timestamp", "created", "updated", "period"]
    for col in df.columns:
        if any(kw in col.lower() for kw in time_keywords):
            # Try to parse as datetime
            try:
                pd.to_datetime(df[col].head(10))
                return col
            except (ValueError, TypeError):
                continue

    return None


def suggest_index_columns(df: pd.DataFrame) -> List[str]:
    """
    Suggest columns that might be good index candidates.

    Args:
        df: DataFrame to analyze

    Returns:
        List of suggested column names
    """
    suggestions = []

    for col in df.columns:
        series = df[col]
        unique_ratio = series.nunique() / len(series)

        # High uniqueness suggests ID-like column
        if unique_ratio > 0.95:
            # Check for ID-like names
            if any(x in col.lower() for x in ["id", "key", "code", "uuid"]):
                suggestions.append(col)
            # Or if it's sequential numbers
            elif pd.api.types.is_integer_dtype(series):
                if series.is_monotonic_increasing or series.is_monotonic_decreasing:
                    suggestions.append(col)

    return suggestions
