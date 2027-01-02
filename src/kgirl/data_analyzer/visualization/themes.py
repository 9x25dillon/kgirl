"""
Chart themes and color palettes for visualization.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


@dataclass
class ChartTheme:
    """Configuration for chart visual styling."""

    name: str = "default"
    background_color: str = "#ffffff"
    text_color: str = "#333333"
    grid_color: str = "#e0e0e0"
    font_family: str = "sans-serif"
    font_size: int = 12
    title_size: int = 16
    colors: List[str] = field(default_factory=lambda: [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
        "#bcbd22", "#17becf",
    ])
    figure_width: float = 12.0
    figure_height: float = 8.0
    dpi: int = 100
    grid_alpha: float = 0.3
    legend_location: str = "best"

    def to_matplotlib_rcparams(self) -> Dict[str, Any]:
        """Convert theme to matplotlib rcParams dict."""
        return {
            "figure.figsize": (self.figure_width, self.figure_height),
            "figure.dpi": self.dpi,
            "figure.facecolor": self.background_color,
            "axes.facecolor": self.background_color,
            "axes.edgecolor": self.grid_color,
            "axes.labelcolor": self.text_color,
            "axes.grid": True,
            "grid.color": self.grid_color,
            "grid.alpha": self.grid_alpha,
            "text.color": self.text_color,
            "xtick.color": self.text_color,
            "ytick.color": self.text_color,
            "font.family": self.font_family,
            "font.size": self.font_size,
            "axes.titlesize": self.title_size,
            "legend.loc": self.legend_location,
        }

    def to_plotly_layout(self) -> Dict[str, Any]:
        """Convert theme to plotly layout dict."""
        return {
            "paper_bgcolor": self.background_color,
            "plot_bgcolor": self.background_color,
            "font": {
                "family": self.font_family,
                "size": self.font_size,
                "color": self.text_color,
            },
            "title": {"font": {"size": self.title_size}},
            "xaxis": {
                "gridcolor": self.grid_color,
                "zerolinecolor": self.grid_color,
            },
            "yaxis": {
                "gridcolor": self.grid_color,
                "zerolinecolor": self.grid_color,
            },
            "colorway": self.colors,
            "width": int(self.figure_width * self.dpi),
            "height": int(self.figure_height * self.dpi),
        }


DEFAULT_THEME = ChartTheme(name="default")

DARK_THEME = ChartTheme(
    name="dark",
    background_color="#1e1e2e",
    text_color="#cdd6f4",
    grid_color="#45475a",
    colors=[
        "#89b4fa", "#fab387", "#a6e3a1", "#f38ba8",
        "#cba6f7", "#f5c2e7", "#94e2d5", "#bac2de",
        "#f9e2af", "#89dceb",
    ],
    grid_alpha=0.2,
)

THEMES: Dict[str, ChartTheme] = {
    "default": DEFAULT_THEME,
    "dark": DARK_THEME,
}


def get_theme(name: str = "default") -> ChartTheme:
    """Get a theme by name."""
    return THEMES.get(name, DEFAULT_THEME)
