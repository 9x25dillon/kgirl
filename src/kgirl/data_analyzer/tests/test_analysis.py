"""
Tests for analysis engines.
"""

import pytest
import pandas as pd
import numpy as np

from kgirl.data_analyzer.analysis import (
    StatisticalEngine,
    CorrelationEngine,
    AnomalyDetector,
    TimeSeriesAnalyzer,
    PatternEngine,
)


class TestStatisticalEngine:
    """Tests for statistical analysis."""

    def test_descriptive_stats(self, sample_numeric_df):
        """Test computing descriptive statistics."""
        engine = StatisticalEngine()
        stats = engine.descriptive_stats(sample_numeric_df, ["value_a"])

        assert len(stats) == 1
        stat = stats[0]

        assert stat.column == "value_a"
        assert stat.count == 100
        assert stat.mean is not None
        assert stat.std is not None
        assert stat.min is not None
        assert stat.max is not None
        assert stat.median is not None

    def test_distribution_analysis(self, sample_numeric_df):
        """Test distribution analysis."""
        engine = StatisticalEngine()
        dist = engine.distribution_analysis(sample_numeric_df, "value_a")

        assert dist["type"] == "numeric"
        assert "histogram" in dist
        assert "counts" in dist["histogram"]
        assert "bin_edges" in dist["histogram"]

    def test_summary_statistics(self, sample_numeric_df):
        """Test summary statistics."""
        engine = StatisticalEngine()
        summary = engine.summary_statistics(sample_numeric_df)

        assert summary["row_count"] == 100
        assert summary["column_count"] == 5
        assert summary["numeric_columns"] > 0
        assert "columns" in summary


class TestCorrelationEngine:
    """Tests for correlation analysis."""

    def test_pairwise_correlations(self, sample_correlated_df):
        """Test computing pairwise correlations."""
        engine = CorrelationEngine()
        correlations = engine.pairwise_correlations(sample_correlated_df)

        assert len(correlations) > 0

        # Find x-y correlation (should be high positive)
        xy_corr = next(
            (c for c in correlations if
             (c.column1 == "x" and c.column2 == "y") or
             (c.column1 == "y" and c.column2 == "x")),
            None
        )
        assert xy_corr is not None
        assert xy_corr.pearson > 0.8  # Strong positive

    def test_correlation_matrix(self, sample_correlated_df):
        """Test correlation matrix."""
        engine = CorrelationEngine()
        result = engine.correlation_matrix(sample_correlated_df)

        assert "matrix" in result
        assert "columns" in result
        assert len(result["columns"]) == 4

    def test_find_strong_correlations(self, sample_correlated_df):
        """Test finding strong correlations."""
        engine = CorrelationEngine()
        strong = engine.find_strong_correlations(sample_correlated_df, threshold=0.7)

        # Should find x-y and x-z as strongly correlated
        assert len(strong) >= 2

    def test_correlation_with_target(self, sample_correlated_df):
        """Test correlation with target column."""
        engine = CorrelationEngine()
        correlations = engine.correlation_with_target(sample_correlated_df, "y")

        # x should have highest correlation with y
        assert correlations[0][0] == "x"
        assert abs(correlations[0][1]) > 0.8


class TestAnomalyDetector:
    """Tests for anomaly detection."""

    def test_detect_zscore(self, sample_with_outliers_df):
        """Test z-score outlier detection."""
        detector = AnomalyDetector()
        anomalies = detector.detect_zscore(sample_with_outliers_df, threshold=2.5)

        assert len(anomalies) > 0
        # Should detect the extreme outliers we added
        outlier_indices = {a.row_index for a in anomalies}
        assert 2 in outlier_indices  # The 250 value

    def test_detect_iqr(self, sample_with_outliers_df):
        """Test IQR outlier detection."""
        detector = AnomalyDetector()
        anomalies = detector.detect_iqr(sample_with_outliers_df, multiplier=1.5)

        assert len(anomalies) > 0

    def test_detect_method_selection(self, sample_with_outliers_df):
        """Test selecting detection method."""
        detector = AnomalyDetector()

        zscore_anomalies = detector.detect(sample_with_outliers_df, method="zscore")
        iqr_anomalies = detector.detect(sample_with_outliers_df, method="iqr")

        # Both should find anomalies
        assert len(zscore_anomalies) > 0
        assert len(iqr_anomalies) > 0

    def test_anomaly_summary(self, sample_with_outliers_df):
        """Test anomaly summary generation."""
        detector = AnomalyDetector()
        anomalies = detector.detect(sample_with_outliers_df)
        summary = detector.summary(anomalies, sample_with_outliers_df)

        assert "total_anomalies" in summary
        assert "affected_rows" in summary
        assert "by_column" in summary


class TestTimeSeriesAnalyzer:
    """Tests for time series analysis."""

    def test_analyze_trends(self, sample_timeseries_df):
        """Test trend analysis."""
        analyzer = TimeSeriesAnalyzer()
        result = analyzer.analyze_trends(
            sample_timeseries_df,
            time_column="date",
            value_column="value"
        )

        assert "trend" in result
        assert "direction" in result["trend"]
        assert "slope" in result["trend"]
        assert "r_squared" in result["trend"]

    def test_detect_seasonality(self, sample_timeseries_df):
        """Test seasonality detection."""
        analyzer = TimeSeriesAnalyzer()
        result = analyzer.detect_seasonality(
            sample_timeseries_df,
            time_column="date",
            value_column="value"
        )

        # Result should contain period analysis
        assert any("period_" in key for key in result.keys())

    def test_decompose(self, sample_timeseries_df):
        """Test time series decomposition."""
        analyzer = TimeSeriesAnalyzer()
        result = analyzer.decompose(
            sample_timeseries_df,
            time_column="date",
            value_column="value",
            period=7
        )

        assert "components" in result
        assert "trend" in result["components"]
        assert "seasonal" in result["components"]
        assert "residual" in result["components"]


class TestPatternEngine:
    """Tests for pattern discovery."""

    def test_entropy_analysis(self, sample_numeric_df):
        """Test entropy analysis."""
        engine = PatternEngine()
        result = engine.entropy_analysis(sample_numeric_df)

        # Should have entropy for each column
        assert "value_a" in result
        assert "entropy" in result["value_a"]

    def test_find_relationships(self, sample_correlated_df):
        """Test finding relationships."""
        engine = PatternEngine()
        result = engine.find_relationships(sample_correlated_df)

        assert "numeric_relationships" in result
        # Should find the strong correlations
        assert len(result["numeric_relationships"]) > 0

    def test_clustering(self, sample_numeric_df):
        """Test clustering."""
        engine = PatternEngine()
        result = engine.clustering(sample_numeric_df, n_clusters=3)

        assert "method" in result
        assert "labels" in result
        assert "cluster_stats" in result
        assert len(result["labels"]) == 100
