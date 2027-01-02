"""
Automatic insight generator - analyzes data and produces actionable insights.
"""

from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

from ..models.schemas import InsightInfo
from ..analysis import (
    StatisticalEngine,
    CorrelationEngine,
    AnomalyDetector,
    TimeSeriesAnalyzer,
)
from ..ingestion.schema_detector import infer_time_column


class InsightGenerator:
    """Automatically generates insights from data analysis."""

    def __init__(self):
        """Initialize the insight generator."""
        self.stats_engine = StatisticalEngine()
        self.corr_engine = CorrelationEngine()
        self.anomaly_detector = AnomalyDetector()
        self.ts_analyzer = TimeSeriesAnalyzer()

    def generate(self, df: pd.DataFrame) -> List[InsightInfo]:
        """
        Generate all insights for a DataFrame.

        Args:
            df: DataFrame to analyze

        Returns:
            List of InsightInfo objects
        """
        insights = []

        # Data quality insights
        insights.extend(self._quality_insights(df))

        # Statistical insights
        insights.extend(self._statistical_insights(df))

        # Correlation insights
        insights.extend(self._correlation_insights(df))

        # Anomaly insights
        insights.extend(self._anomaly_insights(df))

        # Distribution insights
        insights.extend(self._distribution_insights(df))

        # Time series insights (if applicable)
        insights.extend(self._timeseries_insights(df))

        # Sort by severity
        severity_order = {"critical": 0, "warning": 1, "info": 2}
        insights.sort(key=lambda x: severity_order.get(x.severity, 3))

        return insights

    def _quality_insights(self, df: pd.DataFrame) -> List[InsightInfo]:
        """Generate data quality insights."""
        insights = []

        # Missing values
        missing_ratio = df.isna().sum().sum() / (len(df) * len(df.columns))
        if missing_ratio > 0.1:
            severity = "critical" if missing_ratio > 0.3 else "warning"
            insights.append(InsightInfo(
                insight_type="quality",
                title="High Missing Value Rate",
                description=f"{missing_ratio*100:.1f}% of data is missing. This may significantly impact analysis quality.",
                severity=severity,
                confidence=1.0,
                details={
                    "missing_ratio": missing_ratio,
                    "columns_with_missing": df.columns[df.isna().any()].tolist(),
                },
            ))

        # Per-column missing
        for col in df.columns:
            col_missing = df[col].isna().sum() / len(df)
            if col_missing > 0.5:
                insights.append(InsightInfo(
                    insight_type="quality",
                    title=f"Column '{col}' is Mostly Empty",
                    description=f"{col_missing*100:.1f}% of values are missing. Consider removing or imputing.",
                    severity="warning",
                    confidence=1.0,
                    details={"column": col, "missing_ratio": col_missing},
                ))

        # Duplicates
        dup_ratio = df.duplicated().sum() / len(df)
        if dup_ratio > 0.1:
            insights.append(InsightInfo(
                insight_type="quality",
                title="Significant Duplicate Rows",
                description=f"{dup_ratio*100:.1f}% of rows are duplicates.",
                severity="warning" if dup_ratio > 0.2 else "info",
                confidence=1.0,
                details={"duplicate_ratio": dup_ratio},
            ))

        # Constant columns
        for col in df.columns:
            if df[col].nunique() == 1:
                insights.append(InsightInfo(
                    insight_type="quality",
                    title=f"Constant Column: '{col}'",
                    description=f"Column has only one value. It provides no discriminative information.",
                    severity="info",
                    confidence=1.0,
                    details={"column": col, "value": str(df[col].iloc[0])},
                ))

        return insights

    def _statistical_insights(self, df: pd.DataFrame) -> List[InsightInfo]:
        """Generate statistical insights."""
        insights = []
        numeric_df = df.select_dtypes(include=[np.number])

        for col in numeric_df.columns:
            series = numeric_df[col].dropna()
            if len(series) < 10:
                continue

            # Highly skewed distributions
            try:
                from scipy.stats import skew
                skewness = skew(series)
                if abs(skewness) > 2:
                    direction = "right" if skewness > 0 else "left"
                    insights.append(InsightInfo(
                        insight_type="distribution",
                        title=f"Highly Skewed: '{col}'",
                        description=f"Column is heavily {direction}-skewed (skewness: {skewness:.2f}). Consider log transformation.",
                        severity="info",
                        confidence=0.9,
                        details={"column": col, "skewness": float(skewness)},
                    ))
            except Exception:
                pass

            # High variance
            cv = series.std() / series.mean() if series.mean() != 0 else 0
            if cv > 2:
                insights.append(InsightInfo(
                    insight_type="distribution",
                    title=f"High Variability: '{col}'",
                    description=f"Coefficient of variation is {cv:.2f}. Data has high relative variability.",
                    severity="info",
                    confidence=0.85,
                    details={"column": col, "cv": float(cv)},
                ))

        return insights

    def _correlation_insights(self, df: pd.DataFrame) -> List[InsightInfo]:
        """Generate correlation insights."""
        insights = []

        # Find strong correlations
        strong_corrs = self.corr_engine.find_strong_correlations(df, threshold=0.8)

        for corr in strong_corrs[:5]:  # Top 5
            insights.append(InsightInfo(
                insight_type="correlation",
                title=f"Strong Correlation Found",
                description=f"'{corr.column1}' and '{corr.column2}' are highly correlated (r={corr.pearson:.3f}). Possible multicollinearity.",
                severity="info",
                confidence=0.95 if corr.p_value and corr.p_value < 0.01 else 0.8,
                details={
                    "column1": corr.column1,
                    "column2": corr.column2,
                    "pearson": corr.pearson,
                    "spearman": corr.spearman,
                    "p_value": corr.p_value,
                },
            ))

        # Check for perfect correlations (possible duplicate features)
        perfect_corrs = [c for c in strong_corrs if abs(c.pearson or 0) > 0.99]
        if perfect_corrs:
            cols = set()
            for c in perfect_corrs:
                cols.add(c.column1)
                cols.add(c.column2)
            insights.append(InsightInfo(
                insight_type="correlation",
                title="Near-Perfect Correlations Detected",
                description=f"Found {len(perfect_corrs)} nearly identical column pairs. Consider removing redundant features.",
                severity="warning",
                confidence=0.95,
                details={"columns": list(cols)},
            ))

        return insights

    def _anomaly_insights(self, df: pd.DataFrame) -> List[InsightInfo]:
        """Generate anomaly insights."""
        insights = []

        anomalies = self.anomaly_detector.detect(df, method="zscore", threshold=3.0)
        summary = self.anomaly_detector.summary(anomalies, df)

        if summary["total_anomalies"] > 0:
            ratio = summary["affected_rows_ratio"]
            severity = "warning" if ratio > 0.05 else "info"

            insights.append(InsightInfo(
                insight_type="anomaly",
                title="Outliers Detected",
                description=f"{summary['total_anomalies']} outliers found in {summary['affected_rows']} rows ({ratio*100:.1f}% of data).",
                severity=severity,
                confidence=0.85,
                details={
                    "total": summary["total_anomalies"],
                    "affected_rows": summary["affected_rows"],
                    "by_column": summary["by_column"],
                },
            ))

            # Column-specific anomaly insights
            for col, info in summary["by_column"].items():
                if info["count"] > 10:
                    insights.append(InsightInfo(
                        insight_type="anomaly",
                        title=f"Many Outliers in '{col}'",
                        description=f"Found {info['count']} outliers (avg score: {info['avg_score']:.2f}).",
                        severity="info",
                        confidence=0.8,
                        details={"column": col, **info},
                    ))

        return insights

    def _distribution_insights(self, df: pd.DataFrame) -> List[InsightInfo]:
        """Generate distribution insights."""
        insights = []
        numeric_df = df.select_dtypes(include=[np.number])

        for col in numeric_df.columns:
            dist = self.stats_engine.distribution_analysis(df, col)

            if dist.get("type") == "numeric":
                # Non-normal distribution
                norm_test = dist.get("normality_test", {})
                if norm_test and not norm_test.get("is_normal", True):
                    best_fit = dist.get("best_fit", {})
                    fit_name = best_fit.get("distribution", "unknown")

                    insights.append(InsightInfo(
                        insight_type="distribution",
                        title=f"Non-Normal Distribution: '{col}'",
                        description=f"Data is not normally distributed. Best fit: {fit_name}. Consider non-parametric tests.",
                        severity="info",
                        confidence=0.9 if norm_test.get("p_value", 0) < 0.01 else 0.7,
                        details={
                            "column": col,
                            "normality_test": norm_test,
                            "best_fit": best_fit,
                        },
                    ))

        # Categorical insights
        cat_df = df.select_dtypes(include=["object", "category"])
        for col in cat_df.columns:
            series = df[col].dropna()
            unique_count = series.nunique()

            # High cardinality
            if unique_count > len(series) * 0.5 and unique_count > 50:
                insights.append(InsightInfo(
                    insight_type="distribution",
                    title=f"High Cardinality: '{col}'",
                    description=f"Column has {unique_count} unique values ({unique_count/len(series)*100:.0f}% of rows). May need encoding strategy.",
                    severity="info",
                    confidence=1.0,
                    details={"column": col, "unique_count": unique_count},
                ))

            # Imbalanced categories
            value_counts = series.value_counts()
            if len(value_counts) > 1:
                top_pct = value_counts.iloc[0] / len(series)
                if top_pct > 0.9:
                    insights.append(InsightInfo(
                        insight_type="distribution",
                        title=f"Highly Imbalanced: '{col}'",
                        description=f"Top value '{value_counts.index[0]}' appears in {top_pct*100:.1f}% of rows.",
                        severity="warning" if top_pct > 0.95 else "info",
                        confidence=1.0,
                        details={
                            "column": col,
                            "top_value": str(value_counts.index[0]),
                            "top_percentage": top_pct,
                        },
                    ))

        return insights

    def _timeseries_insights(self, df: pd.DataFrame) -> List[InsightInfo]:
        """Generate time series insights if applicable."""
        insights = []

        time_col = infer_time_column(df)
        if not time_col:
            return insights

        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for value_col in numeric_cols[:3]:  # Check first 3 numeric columns
            try:
                trend = self.ts_analyzer.analyze_trends(df, time_col, value_col)

                if "error" in trend:
                    continue

                trend_info = trend.get("trend", {})
                direction = trend_info.get("direction", "")
                r_squared = trend_info.get("r_squared", 0)

                if direction in ["increasing", "decreasing"] and r_squared > 0.5:
                    growth = trend.get("growth", {}).get("total", 0)

                    insights.append(InsightInfo(
                        insight_type="trend",
                        title=f"Significant Trend in '{value_col}'",
                        description=f"Clear {direction} trend (R²={r_squared:.2f}). Total change: {growth*100:.1f}%.",
                        severity="info",
                        confidence=r_squared,
                        details={
                            "column": value_col,
                            "time_column": time_col,
                            "direction": direction,
                            "r_squared": r_squared,
                            "growth": growth,
                        },
                    ))

                # Seasonality
                seasonality = self.ts_analyzer.detect_seasonality(df, time_col, value_col)
                strongest = seasonality.get("strongest", {})
                if strongest.get("autocorrelation", 0) > 0.3:
                    insights.append(InsightInfo(
                        insight_type="trend",
                        title=f"Seasonality in '{value_col}'",
                        description=f"Detected seasonal pattern with period {strongest.get('period')}.",
                        severity="info",
                        confidence=abs(strongest.get("autocorrelation", 0)),
                        details={
                            "column": value_col,
                            "period": strongest.get("period"),
                            "autocorrelation": strongest.get("autocorrelation"),
                        },
                    ))

            except Exception:
                continue

        return insights


def generate_insights(df: pd.DataFrame) -> List[InsightInfo]:
    """
    Convenience function to generate insights.

    Args:
        df: DataFrame to analyze

    Returns:
        List of InsightInfo objects
    """
    generator = InsightGenerator()
    return generator.generate(df)
