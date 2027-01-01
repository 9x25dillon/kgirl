"""
Statistical analysis engine - all computations done locally with numpy/scipy/pandas.
"""

from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from scipy import stats as scipy_stats

from ..models.schemas import StatisticsResult


class StatisticalEngine:
    """Engine for computing descriptive statistics locally."""

    def descriptive_stats(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> List[StatisticsResult]:
        """
        Compute descriptive statistics for specified columns.

        Args:
            df: DataFrame to analyze
            columns: List of columns to analyze (all if None)

        Returns:
            List of StatisticsResult objects
        """
        if columns is None:
            columns = list(df.columns)

        results = []
        for col in columns:
            if col not in df.columns:
                continue
            result = self._compute_column_stats(df, col)
            results.append(result)

        return results

    def _compute_column_stats(self, df: pd.DataFrame, column: str) -> StatisticsResult:
        """Compute statistics for a single column."""
        series = df[column]
        dtype = str(series.dtype)

        # Basic counts
        count = len(series)
        null_count = int(series.isna().sum())
        unique_count = int(series.nunique())

        result = StatisticsResult(
            column=column,
            count=count,
            null_count=null_count,
            unique_count=unique_count,
            dtype=dtype,
        )

        # Numeric statistics
        if pd.api.types.is_numeric_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0:
                result.mean = float(non_null.mean())
                result.std = float(non_null.std()) if len(non_null) > 1 else 0.0
                result.min = float(non_null.min())
                result.max = float(non_null.max())
                result.median = float(non_null.median())
                result.q25 = float(non_null.quantile(0.25))
                result.q75 = float(non_null.quantile(0.75))

                if len(non_null) > 2:
                    result.skewness = float(scipy_stats.skew(non_null))
                    result.kurtosis = float(scipy_stats.kurtosis(non_null))

        # Categorical statistics
        else:
            non_null = series.dropna()
            if len(non_null) > 0:
                mode_result = non_null.mode()
                if len(mode_result) > 0:
                    result.mode = str(mode_result.iloc[0])
                result.top_values = non_null.value_counts().head(10).to_dict()

        return result

    def distribution_analysis(
        self,
        df: pd.DataFrame,
        column: str,
        bins: int = 50,
    ) -> Dict[str, Any]:
        """
        Analyze the distribution of a numeric column.

        Args:
            df: DataFrame
            column: Column name to analyze
            bins: Number of histogram bins

        Returns:
            Dictionary with distribution analysis results
        """
        series = df[column].dropna()

        if not pd.api.types.is_numeric_dtype(series):
            # Categorical distribution
            value_counts = series.value_counts()
            return {
                "type": "categorical",
                "column": column,
                "value_counts": value_counts.to_dict(),
                "mode": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                "entropy": self._compute_entropy(value_counts.values),
            }

        if len(series) == 0:
            return {"type": "empty", "column": column}

        # Histogram
        hist, bin_edges = np.histogram(series, bins=bins)

        # Normality test (Shapiro-Wilk for small samples, D'Agostino for larger)
        normality_test = None
        if len(series) >= 8:
            if len(series) <= 5000:
                try:
                    stat, p_value = scipy_stats.shapiro(series.sample(min(5000, len(series))))
                    normality_test = {
                        "test": "shapiro-wilk",
                        "statistic": float(stat),
                        "p_value": float(p_value),
                        "is_normal": p_value > 0.05,
                    }
                except Exception:
                    pass
            else:
                try:
                    stat, p_value = scipy_stats.normaltest(series)
                    normality_test = {
                        "test": "dagostino",
                        "statistic": float(stat),
                        "p_value": float(p_value),
                        "is_normal": p_value > 0.05,
                    }
                except Exception:
                    pass

        # Try to fit common distributions
        best_fit = self._fit_distribution(series)

        return {
            "type": "numeric",
            "column": column,
            "histogram": {
                "counts": hist.tolist(),
                "bin_edges": bin_edges.tolist(),
            },
            "normality_test": normality_test,
            "best_fit": best_fit,
            "percentiles": {
                "1%": float(series.quantile(0.01)),
                "5%": float(series.quantile(0.05)),
                "10%": float(series.quantile(0.10)),
                "25%": float(series.quantile(0.25)),
                "50%": float(series.quantile(0.50)),
                "75%": float(series.quantile(0.75)),
                "90%": float(series.quantile(0.90)),
                "95%": float(series.quantile(0.95)),
                "99%": float(series.quantile(0.99)),
            },
        }

    def _compute_entropy(self, counts: np.ndarray) -> float:
        """Compute Shannon entropy from counts."""
        total = counts.sum()
        if total == 0:
            return 0.0
        probs = counts / total
        probs = probs[probs > 0]
        return float(-np.sum(probs * np.log2(probs)))

    def _fit_distribution(self, series: pd.Series) -> Optional[Dict[str, Any]]:
        """Try to fit common distributions to the data."""
        distributions = ["norm", "expon", "lognorm", "gamma"]
        best_fit = None
        best_sse = float("inf")

        for dist_name in distributions:
            try:
                dist = getattr(scipy_stats, dist_name)
                params = dist.fit(series)

                # Compute SSE
                hist, bin_edges = np.histogram(series, bins=50, density=True)
                bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
                pdf = dist.pdf(bin_centers, *params)
                sse = np.sum((hist - pdf) ** 2)

                if sse < best_sse:
                    best_sse = sse
                    best_fit = {
                        "distribution": dist_name,
                        "parameters": [float(p) for p in params],
                        "sse": float(sse),
                    }
            except Exception:
                continue

        return best_fit

    def summary_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute overall summary statistics for a DataFrame.

        Args:
            df: DataFrame to summarize

        Returns:
            Dictionary with summary statistics
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()

        return {
            "row_count": len(df),
            "column_count": len(df.columns),
            "memory_usage_bytes": int(df.memory_usage(deep=True).sum()),
            "numeric_columns": len(numeric_cols),
            "categorical_columns": len(categorical_cols),
            "datetime_columns": len(datetime_cols),
            "missing_values": int(df.isna().sum().sum()),
            "missing_ratio": float(df.isna().sum().sum() / (len(df) * len(df.columns))) if len(df) > 0 else 0,
            "duplicate_rows": int(df.duplicated().sum()),
            "columns": {
                "numeric": numeric_cols,
                "categorical": categorical_cols,
                "datetime": datetime_cols,
            },
        }


def compute_stats(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> List[StatisticsResult]:
    """
    Convenience function to compute statistics.

    Args:
        df: DataFrame to analyze
        columns: Columns to analyze (all if None)

    Returns:
        List of StatisticsResult objects
    """
    engine = StatisticalEngine()
    return engine.descriptive_stats(df, columns)
