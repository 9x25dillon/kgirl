"""
Visualization module for data analyzer.

Provides static (matplotlib/seaborn) and interactive (plotly) chart generation.
"""

from .themes import ChartTheme, DEFAULT_THEME, DARK_THEME
from .charts import StaticChartEngine
from .interactive import InteractiveChartEngine
from .dashboard import DashboardBuilder

__all__ = [
    "ChartTheme",
    "DEFAULT_THEME",
    "DARK_THEME",
    "StaticChartEngine",
    "InteractiveChartEngine",
    "DashboardBuilder",
]
