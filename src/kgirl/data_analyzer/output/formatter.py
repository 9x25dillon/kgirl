"""
Terminal output formatter using rich.
"""

import json
from typing import Dict, Any, List, Optional

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.syntax import Syntax
    from rich.text import Text
    from rich import box
    HAS_RICH = True
except ImportError:
    HAS_RICH = False


class OutputFormatter:
    """Format analysis results for terminal output."""

    def __init__(self, use_rich: bool = True):
        """
        Initialize the formatter.

        Args:
            use_rich: Whether to use rich formatting (falls back to plain text)
        """
        self.use_rich = use_rich and HAS_RICH
        if self.use_rich:
            self.console = Console()

    def print(self, content: str) -> None:
        """Print content to console."""
        if self.use_rich:
            self.console.print(content)
        else:
            print(content)

    def format_table(
        self,
        data: List[Dict[str, Any]],
        title: Optional[str] = None,
        columns: Optional[List[str]] = None,
    ) -> str:
        """
        Format data as a table.

        Args:
            data: List of dictionaries
            title: Optional table title
            columns: Columns to include (all if None)

        Returns:
            Formatted table string
        """
        if not data:
            return "No data to display"

        if columns is None:
            columns = list(data[0].keys())

        if self.use_rich:
            table = Table(title=title, box=box.ROUNDED)

            for col in columns:
                table.add_column(col, overflow="fold")

            for row in data:
                table.add_row(*[self._format_value(row.get(col, "")) for col in columns])

            # Capture to string
            from io import StringIO
            string_io = StringIO()
            temp_console = Console(file=string_io, force_terminal=True)
            temp_console.print(table)
            return string_io.getvalue()
        else:
            # Plain text table
            return self._plain_table(data, columns, title)

    def _plain_table(
        self,
        data: List[Dict[str, Any]],
        columns: List[str],
        title: Optional[str] = None,
    ) -> str:
        """Create a plain text table."""
        lines = []

        if title:
            lines.append(f"\n{title}")
            lines.append("=" * len(title))

        # Calculate column widths
        widths = {col: len(col) for col in columns}
        for row in data:
            for col in columns:
                val = str(row.get(col, ""))[:50]  # Limit width
                widths[col] = max(widths[col], len(val))

        # Header
        header = " | ".join(col.ljust(widths[col]) for col in columns)
        lines.append(header)
        lines.append("-" * len(header))

        # Rows
        for row in data:
            line = " | ".join(
                str(row.get(col, ""))[:50].ljust(widths[col])
                for col in columns
            )
            lines.append(line)

        return "\n".join(lines)

    def format_stats(self, stats: List[Dict[str, Any]]) -> str:
        """Format statistics results."""
        columns = ["column", "count", "mean", "std", "min", "max", "null_count"]
        filtered = []

        for stat in stats:
            row = {col: stat.get(col, "") for col in columns}
            # Format numeric values
            for key in ["mean", "std", "min", "max"]:
                if row[key] != "" and row[key] is not None:
                    try:
                        row[key] = f"{float(row[key]):.3f}"
                    except (TypeError, ValueError):
                        pass
            filtered.append(row)

        return self.format_table(filtered, "Descriptive Statistics", columns)

    def format_correlations(self, correlations: List[Dict[str, Any]]) -> str:
        """Format correlation results."""
        columns = ["column1", "column2", "pearson", "spearman", "p_value"]
        filtered = []

        for corr in correlations:
            row = {col: corr.get(col, "") for col in columns}
            for key in ["pearson", "spearman", "p_value"]:
                if row[key] != "" and row[key] is not None:
                    row[key] = f"{float(row[key]):.4f}"
            filtered.append(row)

        return self.format_table(filtered, "Correlations", columns)

    def format_anomalies(self, anomalies: List[Dict[str, Any]]) -> str:
        """Format anomaly detection results."""
        columns = ["row_index", "column", "value", "score", "method"]
        return self.format_table(anomalies[:50], "Detected Anomalies (top 50)", columns)

    def format_insights(self, insights: List[Dict[str, Any]]) -> str:
        """Format insight results."""
        if self.use_rich:
            lines = []
            for insight in insights:
                severity = insight.get("severity", "info")
                color = {"critical": "red", "warning": "yellow", "info": "blue"}.get(severity, "white")

                lines.append(f"[{color}][{severity.upper()}][/{color}] {insight.get('title', 'Unknown')}")
                lines.append(f"  {insight.get('description', '')}")
                lines.append("")

            return "\n".join(lines)
        else:
            lines = []
            for insight in insights:
                severity = insight.get("severity", "info")
                lines.append(f"[{severity.upper()}] {insight.get('title', 'Unknown')}")
                lines.append(f"  {insight.get('description', '')}")
                lines.append("")
            return "\n".join(lines)

    def format_summary(self, summary: Dict[str, Any]) -> str:
        """Format dataset summary."""
        if self.use_rich:
            lines = [
                f"[bold]Dataset Summary[/bold]",
                f"Rows: {summary.get('row_count', 'N/A')}",
                f"Columns: {summary.get('column_count', 'N/A')}",
                f"Memory: {self._format_bytes(summary.get('memory_usage_bytes', 0))}",
                "",
                f"Missing values: {summary.get('missing_values', 0)} ({summary.get('missing_ratio', 0)*100:.1f}%)",
                f"Duplicate rows: {summary.get('duplicate_rows', 0)}",
                "",
                f"Numeric columns: {summary.get('numeric_columns', 0)}",
                f"Categorical columns: {summary.get('categorical_columns', 0)}",
                f"Datetime columns: {summary.get('datetime_columns', 0)}",
            ]
            return "\n".join(lines)
        else:
            return json.dumps(summary, indent=2, default=str)

    def format_json(self, data: Any, indent: int = 2) -> str:
        """Format data as JSON."""
        if self.use_rich:
            json_str = json.dumps(data, indent=indent, default=str)
            syntax = Syntax(json_str, "json", theme="monokai")
            from io import StringIO
            string_io = StringIO()
            temp_console = Console(file=string_io, force_terminal=True)
            temp_console.print(syntax)
            return string_io.getvalue()
        else:
            return json.dumps(data, indent=indent, default=str)

    def format_csv(self, data: List[Dict[str, Any]]) -> str:
        """Format data as CSV."""
        if not data:
            return ""

        columns = list(data[0].keys())
        lines = [",".join(columns)]

        for row in data:
            values = []
            for col in columns:
                val = str(row.get(col, ""))
                # Escape quotes and wrap if needed
                if "," in val or '"' in val or "\n" in val:
                    val = '"' + val.replace('"', '""') + '"'
                values.append(val)
            lines.append(",".join(values))

        return "\n".join(lines)

    def _format_value(self, value: Any) -> str:
        """Format a single value for display."""
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.4f}"
        if isinstance(value, dict):
            return json.dumps(value, default=str)[:50]
        return str(value)[:100]

    def _format_bytes(self, bytes_value: int) -> str:
        """Format bytes to human readable."""
        for unit in ["B", "KB", "MB", "GB"]:
            if abs(bytes_value) < 1024:
                return f"{bytes_value:.1f} {unit}"
            bytes_value /= 1024
        return f"{bytes_value:.1f} TB"


def format_results(
    results: Dict[str, Any],
    format_type: str = "table",
    result_type: Optional[str] = None,
) -> str:
    """
    Convenience function to format results.

    Args:
        results: Analysis results
        format_type: Output format ('table', 'json', 'csv')
        result_type: Type of results for specialized formatting

    Returns:
        Formatted string
    """
    formatter = OutputFormatter()

    if format_type == "json":
        return formatter.format_json(results)
    elif format_type == "csv":
        if isinstance(results, list):
            return formatter.format_csv(results)
        elif isinstance(results, dict) and "results" in results:
            return formatter.format_csv(results["results"])
        return formatter.format_json(results)
    else:
        # Table format based on result type
        data = results.get("results", results) if isinstance(results, dict) else results

        if result_type == "statistics" or result_type == "stats":
            return formatter.format_stats(data if isinstance(data, list) else [data])
        elif result_type == "correlation":
            return formatter.format_correlations(data if isinstance(data, list) else [data])
        elif result_type == "anomaly":
            anomalies = data.get("anomalies", data) if isinstance(data, dict) else data
            return formatter.format_anomalies(anomalies if isinstance(anomalies, list) else [])
        elif result_type == "insights":
            return formatter.format_insights(data if isinstance(data, list) else [data])
        elif result_type == "summary":
            return formatter.format_summary(data if isinstance(data, dict) else results)
        elif isinstance(data, list):
            return formatter.format_table(data)
        else:
            return formatter.format_json(results)
