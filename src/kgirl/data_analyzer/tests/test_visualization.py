"""
Tests for visualization module.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os

from kgirl.data_analyzer.visualization.themes import (
    ChartTheme,
    DEFAULT_THEME,
    DARK_THEME,
    get_theme,
)
from kgirl.data_analyzer.visualization.charts import (
    StaticChartEngine,
    MATPLOTLIB_AVAILABLE,
)
from kgirl.data_analyzer.visualization.interactive import (
    InteractiveChartEngine,
    PLOTLY_AVAILABLE,
)
from kgirl.data_analyzer.visualization.dashboard import DashboardBuilder
from kgirl.data_analyzer.models.schemas import (
    AnomalyResult,
    InsightInfo,
    ChartSpec,
)


class TestChartTheme:
    """Tests for chart themes."""

    def test_default_theme_exists(self):
        assert DEFAULT_THEME is not None
        assert DEFAULT_THEME.name == "default"

    def test_dark_theme_exists(self):
        assert DARK_THEME is not None
        assert DARK_THEME.name == "dark"
        assert DARK_THEME.background_color == "#1e1e2e"

    def test_get_theme_default(self):
        theme = get_theme("default")
        assert theme.name == "default"

    def test_get_theme_dark(self):
        theme = get_theme("dark")
        assert theme.name == "dark"

    def test_get_theme_unknown_returns_default(self):
        theme = get_theme("nonexistent")
        assert theme.name == "default"

    def test_to_matplotlib_rcparams(self):
        params = DEFAULT_THEME.to_matplotlib_rcparams()
        assert "figure.figsize" in params
        assert "figure.dpi" in params
        assert params["axes.grid"] is True

    def test_to_plotly_layout(self):
        layout = DEFAULT_THEME.to_plotly_layout()
        assert "paper_bgcolor" in layout
        assert "font" in layout
        assert "colorway" in layout

    def test_custom_theme(self):
        theme = ChartTheme(
            name="custom",
            background_color="#000000",
            colors=["#ff0000"],
        )
        assert theme.name == "custom"
        assert len(theme.colors) == 1


@pytest.mark.skipif(not MATPLOTLIB_AVAILABLE, reason="matplotlib not installed")
class TestStaticChartEngine:
    """Tests for static chart generation."""

    def test_histogram(self, sample_numeric_df):
        engine = StaticChartEngine()
        result = engine.histogram(sample_numeric_df, "value_a")
        assert isinstance(result, bytes)
        assert len(result) > 0

    def test_histogram_to_file(self, sample_numeric_df, tmp_path):
        engine = StaticChartEngine()
        output = tmp_path / "hist.png"
        result = engine.histogram(sample_numeric_df, "value_a", output=output)
        assert isinstance(result, Path)
        assert result.exists()
        assert result.stat().st_size > 0

    def test_box_plot(self, sample_numeric_df):
        engine = StaticChartEngine()
        result = engine.box_plot(sample_numeric_df, columns=["value_a", "value_b"])
        assert isinstance(result, bytes)

    def test_violin_plot(self, sample_numeric_df):
        engine = StaticChartEngine()
        result = engine.violin_plot(sample_numeric_df, columns=["value_a", "value_b"])
        assert isinstance(result, bytes)

    def test_correlation_heatmap(self, sample_correlated_df):
        engine = StaticChartEngine()
        result = engine.correlation_heatmap(sample_correlated_df)
        assert isinstance(result, bytes)

    def test_anomaly_scatter(self, sample_with_outliers_df):
        engine = StaticChartEngine()
        anomalies = [
            AnomalyResult(row_index=0, column="value", value=200, score=10.0, method="zscore", threshold=3.0),
            AnomalyResult(row_index=2, column="value", value=250, score=15.0, method="zscore", threshold=3.0),
        ]
        # Need 2 numeric columns
        df = sample_with_outliers_df.copy()
        df["value2"] = np.random.normal(50, 5, len(df))
        result = engine.anomaly_scatter(df, anomalies)
        assert isinstance(result, bytes)

    def test_timeseries_plot(self, sample_timeseries_df):
        engine = StaticChartEngine()
        result = engine.timeseries_plot(sample_timeseries_df, "date", "value")
        assert isinstance(result, bytes)

    def test_cluster_scatter(self, sample_numeric_df):
        engine = StaticChartEngine()
        labels = [i % 3 for i in range(len(sample_numeric_df))]
        result = engine.cluster_scatter(sample_numeric_df, labels, "value_a", "value_b")
        assert isinstance(result, bytes)

    def test_insight_dashboard(self, sample_numeric_df):
        engine = StaticChartEngine()
        insights = [
            InsightInfo(insight_type="quality", title="Test", description="Test insight", severity="info"),
            InsightInfo(insight_type="anomaly", title="Outlier", description="Found outlier", severity="warning"),
        ]
        result = engine.insight_dashboard(sample_numeric_df, insights)
        assert isinstance(result, bytes)

    def test_with_dark_theme(self, sample_numeric_df):
        engine = StaticChartEngine(DARK_THEME)
        result = engine.histogram(sample_numeric_df, "value_a")
        assert isinstance(result, bytes)


@pytest.mark.skipif(not PLOTLY_AVAILABLE, reason="plotly not installed")
class TestInteractiveChartEngine:
    """Tests for interactive chart generation."""

    def test_histogram(self, sample_numeric_df):
        engine = InteractiveChartEngine()
        result = engine.histogram(sample_numeric_df, "value_a")
        assert isinstance(result, dict)
        assert "data" in result
        assert "layout" in result

    def test_box_plot(self, sample_numeric_df):
        engine = InteractiveChartEngine()
        result = engine.box_plot(sample_numeric_df, columns=["value_a", "value_b"])
        assert isinstance(result, dict)
        assert "data" in result

    def test_correlation_heatmap(self, sample_correlated_df):
        engine = InteractiveChartEngine()
        result = engine.correlation_heatmap(sample_correlated_df)
        assert isinstance(result, dict)
        assert "data" in result

    def test_dashboard(self, sample_numeric_df):
        engine = InteractiveChartEngine()
        result = engine.dashboard(sample_numeric_df)
        assert isinstance(result, dict)
        assert "data" in result

    def test_timeseries(self, sample_timeseries_df):
        engine = InteractiveChartEngine()
        result = engine.timeseries_plot(sample_timeseries_df, "date", "value")
        assert isinstance(result, dict)


class TestDashboardBuilder:
    """Tests for auto-dashboard builder."""

    def test_detect_chart_types_numeric(self, sample_numeric_df):
        builder = DashboardBuilder()
        charts = builder._detect_chart_types(sample_numeric_df)
        assert "histogram" in charts
        assert "box_plot" in charts
        assert "correlation_heatmap" in charts

    def test_detect_chart_types_timeseries(self, sample_timeseries_df):
        builder = DashboardBuilder()
        charts = builder._detect_chart_types(sample_timeseries_df)
        assert "timeseries" in charts

    def test_detect_chart_types_missing(self, sample_with_missing_df):
        builder = DashboardBuilder()
        charts = builder._detect_chart_types(sample_with_missing_df)
        assert "missing_values" in charts

    @pytest.mark.skipif(
        not MATPLOTLIB_AVAILABLE and not PLOTLY_AVAILABLE,
        reason="No chart engine available",
    )
    def test_auto_dashboard(self, sample_numeric_df, tmp_path):
        builder = DashboardBuilder()
        fmt = "html" if PLOTLY_AVAILABLE else "png"
        output = tmp_path / f"dashboard.{fmt}"
        result = builder.auto_dashboard(sample_numeric_df, output=output, fmt=fmt)
        assert isinstance(result, Path)
        assert result.exists()


class TestChartSpec:
    """Tests for ChartSpec dataclass."""

    def test_chart_spec_defaults(self):
        spec = ChartSpec(chart_type="histogram")
        assert spec.chart_type == "histogram"
        assert spec.output_format == "png"
        assert spec.columns == []

    def test_chart_spec_to_dict(self):
        spec = ChartSpec(
            chart_type="correlation_heatmap",
            columns=["x", "y"],
            title="Test",
        )
        d = spec.to_dict()
        assert d["chart_type"] == "correlation_heatmap"
        assert d["columns"] == ["x", "y"]
        assert d["title"] == "Test"
