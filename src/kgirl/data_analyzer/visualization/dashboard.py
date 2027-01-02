"""
Dashboard builder that auto-selects charts based on dataset schema.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..models.schemas import InsightInfo
from ..analysis import StatisticalEngine, CorrelationEngine, AnomalyDetector
from ..insights import generate_insights
from .themes import ChartTheme, DEFAULT_THEME
from .charts import StaticChartEngine, MATPLOTLIB_AVAILABLE
from .interactive import InteractiveChartEngine, PLOTLY_AVAILABLE

logger = logging.getLogger(__name__)


class DashboardBuilder:
    """Automatically compose charts based on dataset characteristics."""

    def __init__(self, theme: Optional[ChartTheme] = None):
        self.theme = theme or DEFAULT_THEME
        self.static_engine = StaticChartEngine(self.theme)
        self.interactive_engine = InteractiveChartEngine(self.theme)

    def _detect_chart_types(self, df: pd.DataFrame) -> List[str]:
        """Determine which charts are appropriate for this dataset."""
        charts = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        datetime_cols = df.select_dtypes(include=["datetime64"]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        if numeric_cols:
            charts.append("histogram")
            charts.append("box_plot")
        if len(numeric_cols) >= 2:
            charts.append("correlation_heatmap")
        if datetime_cols and numeric_cols:
            charts.append("timeseries")
        if df.isnull().sum().sum() > 0:
            charts.append("missing_values")
        if cat_cols and numeric_cols:
            charts.append("category_breakdown")

        return charts

    def auto_dashboard(
        self,
        df: pd.DataFrame,
        output: Optional[Union[str, Path]] = None,
        fmt: str = "html",
        title: Optional[str] = None,
    ) -> Union[Dict[str, Any], bytes, Path]:
        """Auto-generate a dashboard based on dataset schema.

        Args:
            df: DataFrame to visualize
            output: Output file path (optional)
            fmt: Output format - 'html' for interactive, 'png' for static
            title: Dashboard title

        Returns:
            For html: plotly figure dict or saved path
            For png: bytes or saved path
        """
        dashboard_title = title or "Auto Dashboard"

        if fmt == "html" and PLOTLY_AVAILABLE:
            return self._build_interactive(df, output, dashboard_title)
        elif MATPLOTLIB_AVAILABLE:
            return self._build_static(df, output, dashboard_title)
        else:
            raise RuntimeError("Neither plotly nor matplotlib available for charts")

    def _build_interactive(
        self,
        df: pd.DataFrame,
        output: Optional[Union[str, Path]],
        title: str,
    ) -> Union[Dict[str, Any], Path]:
        """Build interactive HTML dashboard."""
        insights = generate_insights(df)
        fig_dict = self.interactive_engine.dashboard(df, insights, title)

        if output:
            import plotly.io as pio
            fig = pio.from_json(
                __import__("json").dumps(fig_dict)
            )
            html = self.interactive_engine.to_html(fig, title)
            path = Path(output)
            path.write_text(html)
            return path

        return fig_dict

    def _build_static(
        self,
        df: pd.DataFrame,
        output: Optional[Union[str, Path]],
        title: str,
    ) -> Union[bytes, Path]:
        """Build static PNG dashboard."""
        insights = generate_insights(df)
        return self.static_engine.insight_dashboard(df, insights, title, output)

    def chart_for_type(
        self,
        chart_type: str,
        df: pd.DataFrame,
        output: Optional[Union[str, Path]] = None,
        fmt: str = "html",
        **kwargs,
    ) -> Any:
        """Generate a specific chart type.

        Args:
            chart_type: One of histogram, box_plot, violin_plot, correlation_heatmap,
                       anomaly_scatter, timeseries, cluster_scatter, dashboard
            df: DataFrame
            output: Output file path
            fmt: 'html' or 'png'
            **kwargs: Additional arguments passed to chart method
        """
        if fmt == "html" and PLOTLY_AVAILABLE:
            engine = self.interactive_engine
        elif MATPLOTLIB_AVAILABLE:
            engine = self.static_engine
        else:
            raise RuntimeError("No chart engine available")

        method = getattr(engine, chart_type, None)
        if method is None:
            raise ValueError(f"Unknown chart type: {chart_type}")

        if fmt == "html" and PLOTLY_AVAILABLE:
            fig_dict = method(df, **kwargs)
            if output:
                import plotly.io as pio
                fig = pio.from_json(__import__("json").dumps(fig_dict))
                html = self.interactive_engine.to_html(fig)
                Path(output).write_text(html)
                return Path(output)
            return fig_dict
        else:
            return method(df, output=output, **kwargs)
