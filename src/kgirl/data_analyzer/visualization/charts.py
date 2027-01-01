"""
Static chart engine using matplotlib/seaborn.

Produces PNG/SVG chart files from analysis results.
"""

import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from ..models.schemas import (
    StatisticsResult,
    CorrelationResult,
    AnomalyResult,
    InsightInfo,
)
from .themes import ChartTheme, DEFAULT_THEME

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False


class StaticChartEngine:
    """Generate static charts using matplotlib/seaborn."""

    def __init__(self, theme: Optional[ChartTheme] = None):
        self.theme = theme or DEFAULT_THEME
        if MATPLOTLIB_AVAILABLE:
            plt.rcParams.update(self.theme.to_matplotlib_rcparams())

    def _new_figure(
        self,
        width: Optional[float] = None,
        height: Optional[float] = None,
        nrows: int = 1,
        ncols: int = 1,
    ):
        """Create a new figure with theme applied."""
        if not MATPLOTLIB_AVAILABLE:
            raise RuntimeError("matplotlib is required for static charts")
        w = width or self.theme.figure_width
        h = height or self.theme.figure_height
        fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), dpi=self.theme.dpi)
        fig.patch.set_facecolor(self.theme.background_color)
        return fig, axes

    def _save(
        self,
        fig,
        output: Optional[Union[str, Path]] = None,
        fmt: str = "png",
    ) -> Union[bytes, Path]:
        """Save figure to file or return bytes."""
        if output:
            path = Path(output)
            fig.savefig(path, format=fmt, bbox_inches="tight", facecolor=fig.get_facecolor())
            plt.close(fig)
            return path
        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        buf.seek(0)
        return buf.read()

    def histogram(
        self,
        df: pd.DataFrame,
        column: str,
        bins: int = 30,
        title: Optional[str] = None,
        output: Optional[Union[str, Path]] = None,
    ) -> Union[bytes, Path]:
        """Generate histogram for a column."""
        fig, ax = self._new_figure()
        data = df[column].dropna()
        ax.hist(data, bins=bins, color=self.theme.colors[0], edgecolor="white", alpha=0.8)
        ax.set_title(title or f"Distribution of {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
        return self._save(fig, output)

    def box_plot(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        title: Optional[str] = None,
        output: Optional[Union[str, Path]] = None,
    ) -> Union[bytes, Path]:
        """Generate box plot for numeric columns."""
        cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        if not cols:
            raise ValueError("No numeric columns available for box plot")
        fig, ax = self._new_figure()
        plot_df = df[cols].dropna()
        bp = ax.boxplot(
            [plot_df[c].values for c in cols],
            tick_labels=cols,
            patch_artist=True,
        )
        for i, box in enumerate(bp["boxes"]):
            box.set_facecolor(self.theme.colors[i % len(self.theme.colors)])
            box.set_alpha(0.7)
        ax.set_title(title or "Box Plot")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        return self._save(fig, output)

    def violin_plot(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        title: Optional[str] = None,
        output: Optional[Union[str, Path]] = None,
    ) -> Union[bytes, Path]:
        """Generate violin plot for numeric columns."""
        cols = columns or df.select_dtypes(include=[np.number]).columns.tolist()
        if not cols:
            raise ValueError("No numeric columns available for violin plot")
        fig, ax = self._new_figure()
        plot_data = [df[c].dropna().values for c in cols]
        parts = ax.violinplot(plot_data, showmeans=True, showmedians=True)
        for i, pc in enumerate(parts.get("bodies", [])):
            pc.set_facecolor(self.theme.colors[i % len(self.theme.colors)])
            pc.set_alpha(0.7)
        ax.set_xticks(range(1, len(cols) + 1))
        ax.set_xticklabels(cols, rotation=45)
        ax.set_title(title or "Violin Plot")
        fig.tight_layout()
        return self._save(fig, output)

    def correlation_heatmap(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = "pearson",
        title: Optional[str] = None,
        output: Optional[Union[str, Path]] = None,
    ) -> Union[bytes, Path]:
        """Generate correlation heatmap."""
        numeric_df = df.select_dtypes(include=[np.number])
        if columns:
            numeric_df = numeric_df[[c for c in columns if c in numeric_df.columns]]
        if numeric_df.empty:
            raise ValueError("No numeric columns available for correlation heatmap")
        corr_matrix = numeric_df.corr(method=method)
        fig, ax = self._new_figure()
        if SEABORN_AVAILABLE:
            sns.heatmap(
                corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, ax=ax,
                square=True, linewidths=0.5,
            )
        else:
            im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(corr_matrix.columns)))
            ax.set_yticks(range(len(corr_matrix.columns)))
            ax.set_xticklabels(corr_matrix.columns, rotation=45, ha="right")
            ax.set_yticklabels(corr_matrix.columns)
            fig.colorbar(im, ax=ax)
            for i in range(len(corr_matrix)):
                for j in range(len(corr_matrix)):
                    ax.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}",
                            ha="center", va="center", fontsize=8)
        ax.set_title(title or f"Correlation Heatmap ({method})")
        fig.tight_layout()
        return self._save(fig, output)

    def anomaly_scatter(
        self,
        df: pd.DataFrame,
        anomalies: List[AnomalyResult],
        x_column: Optional[str] = None,
        y_column: Optional[str] = None,
        title: Optional[str] = None,
        output: Optional[Union[str, Path]] = None,
    ) -> Union[bytes, Path]:
        """Scatter plot highlighting anomalies."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            raise ValueError("No numeric columns available")
        x_col = x_column or (numeric_cols[0] if len(numeric_cols) > 0 else None)
        y_col = y_column or (numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0])
        if x_col is None:
            raise ValueError("Need at least one numeric column")

        fig, ax = self._new_figure()
        ax.scatter(df[x_col], df[y_col], color=self.theme.colors[0],
                   alpha=0.5, s=20, label="Normal")

        anomaly_indices = {a.row_index for a in anomalies}
        if anomaly_indices:
            mask = df.index.isin(anomaly_indices)
            ax.scatter(df.loc[mask, x_col], df.loc[mask, y_col],
                       color=self.theme.colors[3], s=60, marker="x",
                       linewidths=2, label="Anomaly", zorder=5)
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(title or f"Anomaly Scatter: {x_col} vs {y_col}")
        ax.legend()
        return self._save(fig, output)

    def timeseries_plot(
        self,
        df: pd.DataFrame,
        time_column: str,
        value_column: str,
        title: Optional[str] = None,
        output: Optional[Union[str, Path]] = None,
    ) -> Union[bytes, Path]:
        """Plot time series data."""
        fig, ax = self._new_figure()
        sorted_df = df.sort_values(time_column)
        ax.plot(sorted_df[time_column], sorted_df[value_column],
                color=self.theme.colors[0], linewidth=1.5)
        ax.fill_between(sorted_df[time_column], sorted_df[value_column],
                        alpha=0.1, color=self.theme.colors[0])
        ax.set_xlabel(time_column)
        ax.set_ylabel(value_column)
        ax.set_title(title or f"{value_column} over {time_column}")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        return self._save(fig, output)

    def cluster_scatter(
        self,
        df: pd.DataFrame,
        labels: List[int],
        x_column: Optional[str] = None,
        y_column: Optional[str] = None,
        title: Optional[str] = None,
        output: Optional[Union[str, Path]] = None,
    ) -> Union[bytes, Path]:
        """Scatter plot colored by cluster labels."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) < 2:
            raise ValueError("Need at least 2 numeric columns for cluster scatter")
        x_col = x_column or numeric_cols[0]
        y_col = y_column or numeric_cols[1]

        fig, ax = self._new_figure()
        unique_labels = sorted(set(labels))
        for i, label in enumerate(unique_labels):
            mask = [l == label for l in labels]
            color = self.theme.colors[i % len(self.theme.colors)]
            name = f"Cluster {label}" if label >= 0 else "Noise"
            ax.scatter(
                df.loc[mask, x_col], df.loc[mask, y_col],
                color=color, alpha=0.7, s=30, label=name,
            )
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(title or "Cluster Scatter")
        ax.legend()
        return self._save(fig, output)

    def insight_dashboard(
        self,
        df: pd.DataFrame,
        insights: List[InsightInfo],
        title: Optional[str] = None,
        output: Optional[Union[str, Path]] = None,
    ) -> Union[bytes, Path]:
        """Generate a multi-panel dashboard from insights."""
        fig, axes = self._new_figure(width=16, height=12, nrows=2, ncols=2)
        fig.suptitle(title or "Insight Dashboard", fontsize=self.theme.title_size + 2)

        # Panel 1: Insight severity distribution
        ax = axes[0, 0]
        severities = [i.severity for i in insights] if insights else ["info"]
        severity_counts = {}
        for s in severities:
            severity_counts[s] = severity_counts.get(s, 0) + 1
        colors_map = {"info": self.theme.colors[0], "warning": self.theme.colors[1],
                      "critical": self.theme.colors[3]}
        bar_colors = [colors_map.get(s, self.theme.colors[7]) for s in severity_counts]
        ax.bar(severity_counts.keys(), severity_counts.values(), color=bar_colors)
        ax.set_title("Insights by Severity")
        ax.set_ylabel("Count")

        # Panel 2: Numeric column distributions
        ax = axes[0, 1]
        numeric_cols = df.select_dtypes(include=[np.number]).columns[:4]
        for i, col in enumerate(numeric_cols):
            data = df[col].dropna()
            ax.hist(data, bins=20, alpha=0.5,
                    color=self.theme.colors[i % len(self.theme.colors)], label=col)
        ax.set_title("Column Distributions")
        ax.legend(fontsize=8)

        # Panel 3: Missing data
        ax = axes[1, 0]
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            ax.barh(missing.index[:10], missing.values[:10], color=self.theme.colors[1])
            ax.set_title("Missing Values by Column")
        else:
            ax.text(0.5, 0.5, "No Missing Values", transform=ax.transAxes,
                    ha="center", va="center", fontsize=14)
            ax.set_title("Missing Values")

        # Panel 4: Insight types
        ax = axes[1, 1]
        if insights:
            types = {}
            for i in insights:
                types[i.insight_type] = types.get(i.insight_type, 0) + 1
            ax.pie(types.values(), labels=types.keys(), autopct="%1.0f%%",
                   colors=self.theme.colors[:len(types)])
            ax.set_title("Insight Types")
        else:
            ax.text(0.5, 0.5, "No Insights", transform=ax.transAxes,
                    ha="center", va="center", fontsize=14)
            ax.set_title("Insight Types")

        fig.tight_layout()
        return self._save(fig, output)
