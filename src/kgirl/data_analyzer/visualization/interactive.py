"""
Interactive chart engine using plotly.

Produces plotly JSON dicts and standalone HTML with inline plotly.js.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..models.schemas import AnomalyResult, CorrelationResult, InsightInfo
from .themes import ChartTheme, DEFAULT_THEME

logger = logging.getLogger(__name__)

try:
    import plotly
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


def _require_plotly():
    if not PLOTLY_AVAILABLE:
        raise RuntimeError("plotly is required for interactive charts. Install with: pip install plotly")


class InteractiveChartEngine:
    """Generate interactive charts using plotly."""

    def __init__(self, theme: Optional[ChartTheme] = None):
        self.theme = theme or DEFAULT_THEME

    def _apply_theme(self, fig) -> None:
        """Apply theme to a plotly figure."""
        _require_plotly()
        fig.update_layout(**self.theme.to_plotly_layout())

    def _to_dict(self, fig) -> Dict[str, Any]:
        """Convert plotly figure to JSON-serializable dict."""
        return json.loads(fig.to_json())

    def to_html(self, fig, title: str = "Chart") -> str:
        """Convert plotly figure to standalone HTML with inline plotly.js."""
        _require_plotly()
        return fig.to_html(
            full_html=True,
            include_plotlyjs="cdn",
            config={"responsive": True, "displayModeBar": True},
        )

    def histogram(
        self,
        df: pd.DataFrame,
        column: str,
        bins: int = 30,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Interactive histogram."""
        _require_plotly()
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df[column].dropna(),
            nbinsx=bins,
            marker_color=self.theme.colors[0],
            opacity=0.8,
        ))
        fig.update_layout(
            title=title or f"Distribution of {column}",
            xaxis_title=column,
            yaxis_title="Frequency",
        )
        self._apply_theme(fig)
        return self._to_dict(fig)

    def box_plot(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Interactive box plot."""
        _require_plotly()
        cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        fig = go.Figure()
        for i, col in enumerate(cols):
            fig.add_trace(go.Box(
                y=df[col].dropna(),
                name=col,
                marker_color=self.theme.colors[i % len(self.theme.colors)],
            ))
        fig.update_layout(title=title or "Box Plot")
        self._apply_theme(fig)
        return self._to_dict(fig)

    def correlation_heatmap(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = "pearson",
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Interactive correlation heatmap."""
        _require_plotly()
        numeric_df = df.select_dtypes(include=[np.number])
        if columns:
            numeric_df = numeric_df[[c for c in columns if c in numeric_df.columns]]
        corr = numeric_df.corr(method=method)
        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.columns.tolist(),
            colorscale="RdBu_r",
            zmid=0,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            textfont={"size": 10},
        ))
        fig.update_layout(title=title or f"Correlation Heatmap ({method})")
        self._apply_theme(fig)
        return self._to_dict(fig)

    def anomaly_scatter(
        self,
        df: pd.DataFrame,
        anomalies: List[AnomalyResult],
        x_column: Optional[str] = None,
        y_column: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Interactive scatter plot with anomalies highlighted."""
        _require_plotly()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        x_col = x_column or numeric_cols[0]
        y_col = y_column or (numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0])

        anomaly_indices = {a.row_index for a in anomalies}
        normal_mask = ~df.index.isin(anomaly_indices)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df.loc[normal_mask, x_col],
            y=df.loc[normal_mask, y_col],
            mode="markers",
            name="Normal",
            marker=dict(color=self.theme.colors[0], size=6, opacity=0.5),
        ))
        if anomaly_indices:
            anom_mask = df.index.isin(anomaly_indices)
            fig.add_trace(go.Scatter(
                x=df.loc[anom_mask, x_col],
                y=df.loc[anom_mask, y_col],
                mode="markers",
                name="Anomaly",
                marker=dict(color=self.theme.colors[3], size=10, symbol="x"),
            ))
        fig.update_layout(
            title=title or f"Anomaly Scatter: {x_col} vs {y_col}",
            xaxis_title=x_col,
            yaxis_title=y_col,
        )
        self._apply_theme(fig)
        return self._to_dict(fig)

    def timeseries_plot(
        self,
        df: pd.DataFrame,
        time_column: str,
        value_column: str,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Interactive time series plot."""
        _require_plotly()
        sorted_df = df.sort_values(time_column)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sorted_df[time_column],
            y=sorted_df[value_column],
            mode="lines",
            name=value_column,
            line=dict(color=self.theme.colors[0], width=2),
            fill="tozeroy",
            fillcolor=f"rgba({int(self.theme.colors[0][1:3], 16)}, "
                      f"{int(self.theme.colors[0][3:5], 16)}, "
                      f"{int(self.theme.colors[0][5:7], 16)}, 0.1)",
        ))
        fig.update_layout(
            title=title or f"{value_column} over {time_column}",
            xaxis_title=time_column,
            yaxis_title=value_column,
        )
        self._apply_theme(fig)
        return self._to_dict(fig)

    def cluster_scatter(
        self,
        df: pd.DataFrame,
        labels: List[int],
        x_column: Optional[str] = None,
        y_column: Optional[str] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Interactive scatter colored by cluster."""
        _require_plotly()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        x_col = x_column or numeric_cols[0]
        y_col = y_column or numeric_cols[1]

        fig = go.Figure()
        unique_labels = sorted(set(labels))
        for i, label in enumerate(unique_labels):
            mask = [l == label for l in labels]
            name = f"Cluster {label}" if label >= 0 else "Noise"
            fig.add_trace(go.Scatter(
                x=df.loc[mask, x_col],
                y=df.loc[mask, y_col],
                mode="markers",
                name=name,
                marker=dict(
                    color=self.theme.colors[i % len(self.theme.colors)],
                    size=8, opacity=0.7,
                ),
            ))
        fig.update_layout(
            title=title or "Cluster Scatter",
            xaxis_title=x_col,
            yaxis_title=y_col,
        )
        self._apply_theme(fig)
        return self._to_dict(fig)

    def dashboard(
        self,
        df: pd.DataFrame,
        insights: Optional[List[InsightInfo]] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Multi-panel interactive dashboard."""
        _require_plotly()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=["Distributions", "Correlation Heatmap",
                            "Missing Values", "Column Statistics"],
        )

        # Panel 1: Distribution of first numeric column
        if numeric_cols:
            fig.add_trace(
                go.Histogram(x=df[numeric_cols[0]].dropna(), name=numeric_cols[0],
                             marker_color=self.theme.colors[0]),
                row=1, col=1,
            )

        # Panel 2: Correlation heatmap
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr()
            fig.add_trace(
                go.Heatmap(z=corr.values, x=corr.columns.tolist(),
                           y=corr.columns.tolist(), colorscale="RdBu_r", zmid=0,
                           showscale=False),
                row=1, col=2,
            )

        # Panel 3: Missing values
        missing = df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=True)
        if len(missing) > 0:
            fig.add_trace(
                go.Bar(x=missing.values[:10], y=missing.index[:10],
                       orientation="h", marker_color=self.theme.colors[1]),
                row=2, col=1,
            )

        # Panel 4: Basic stats
        if numeric_cols:
            means = [df[c].mean() for c in numeric_cols[:8]]
            fig.add_trace(
                go.Bar(x=numeric_cols[:8], y=means, name="Mean",
                       marker_color=self.theme.colors[2]),
                row=2, col=2,
            )

        fig.update_layout(
            title_text=title or "Data Dashboard",
            showlegend=False,
        )
        self._apply_theme(fig)
        return self._to_dict(fig)
