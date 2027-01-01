"""
Export utilities for saving analysis results.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Union


class ResultExporter:
    """Export analysis results to various formats."""

    def export(
        self,
        results: Dict[str, Any],
        output_path: Union[str, Path],
        format: str = "json",
    ) -> Path:
        """
        Export results to a file.

        Args:
            results: Analysis results to export
            output_path: Output file path
            format: Export format ('json', 'csv', 'html')

        Returns:
            Path to exported file
        """
        output_path = Path(output_path)

        # Auto-detect format from extension if not specified
        if format == "auto" or not format:
            ext = output_path.suffix.lower().lstrip(".")
            format = ext if ext in ["json", "csv", "html"] else "json"

        # Ensure correct extension
        if not output_path.suffix:
            output_path = output_path.with_suffix(f".{format}")

        exporters = {
            "json": self._export_json,
            "csv": self._export_csv,
            "html": self._export_html,
        }

        exporter = exporters.get(format)
        if not exporter:
            raise ValueError(f"Unsupported format: {format}")

        exporter(results, output_path)
        return output_path

    def _export_json(self, results: Dict[str, Any], path: Path) -> None:
        """Export to JSON."""
        with open(path, "w") as f:
            json.dump(results, f, indent=2, default=str)

    def _export_csv(self, results: Dict[str, Any], path: Path) -> None:
        """Export to CSV."""
        import csv

        # Try to extract list data
        data = results.get("results", results)
        if isinstance(data, dict):
            # Convert dict to list of dicts
            if "by_column" in data:
                data = [{"column": k, **v} for k, v in data["by_column"].items()]
            else:
                data = [{"key": k, "value": v} for k, v in data.items()]

        if not isinstance(data, list):
            data = [data]

        if not data:
            with open(path, "w") as f:
                f.write("")
            return

        # Get all columns
        columns = set()
        for row in data:
            if isinstance(row, dict):
                columns.update(row.keys())
        columns = sorted(columns)

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for row in data:
                if isinstance(row, dict):
                    # Convert nested dicts to strings
                    flat_row = {}
                    for k, v in row.items():
                        if isinstance(v, (dict, list)):
                            flat_row[k] = json.dumps(v, default=str)
                        else:
                            flat_row[k] = v
                    writer.writerow(flat_row)

    def _export_html(self, results: Dict[str, Any], path: Path) -> None:
        """Export to HTML."""
        html = self._generate_html(results)
        with open(path, "w") as f:
            f.write(html)

    def _generate_html(self, results: Dict[str, Any]) -> str:
        """Generate HTML report."""
        html_parts = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            "<meta charset='utf-8'>",
            "<title>Data Analysis Report</title>",
            "<style>",
            self._get_css(),
            "</style>",
            "</head>",
            "<body>",
            "<div class='container'>",
            "<h1>Data Analysis Report</h1>",
        ]

        # Add sections based on result content
        if "summary" in results:
            html_parts.append(self._html_section("Summary", results["summary"]))

        if "statistics" in results:
            html_parts.append(self._html_table_section("Statistics", results["statistics"]))

        if "correlations" in results:
            html_parts.append(self._html_table_section("Correlations", results["correlations"]))

        if "anomalies" in results:
            html_parts.append(self._html_table_section("Anomalies", results["anomalies"]))

        if "insights" in results:
            html_parts.append(self._html_insights_section("Insights", results["insights"]))

        # If no specific sections, show raw results
        if not any(k in results for k in ["summary", "statistics", "correlations", "anomalies", "insights"]):
            html_parts.append(self._html_section("Results", results))

        html_parts.extend([
            "</div>",
            "</body>",
            "</html>",
        ])

        return "\n".join(html_parts)

    def _get_css(self) -> str:
        """Get CSS styles for HTML export."""
        return """
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                line-height: 1.6;
                color: #333;
                max-width: 1200px;
                margin: 0 auto;
                padding: 20px;
                background: #f5f5f5;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            }
            h1 { color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }
            h2 { color: #34495e; margin-top: 30px; }
            table {
                width: 100%;
                border-collapse: collapse;
                margin: 15px 0;
            }
            th, td {
                padding: 10px;
                text-align: left;
                border-bottom: 1px solid #ddd;
            }
            th { background: #3498db; color: white; }
            tr:hover { background: #f5f5f5; }
            .insight {
                padding: 15px;
                margin: 10px 0;
                border-radius: 4px;
                border-left: 4px solid;
            }
            .insight-critical { background: #fee; border-color: #e74c3c; }
            .insight-warning { background: #fef9e7; border-color: #f39c12; }
            .insight-info { background: #ebf5fb; border-color: #3498db; }
            .insight h3 { margin: 0 0 5px 0; }
            .insight p { margin: 0; color: #666; }
            pre {
                background: #f8f8f8;
                padding: 15px;
                border-radius: 4px;
                overflow-x: auto;
            }
            .metric {
                display: inline-block;
                padding: 10px 20px;
                margin: 5px;
                background: #ecf0f1;
                border-radius: 4px;
            }
            .metric-value { font-size: 24px; font-weight: bold; color: #2c3e50; }
            .metric-label { font-size: 12px; color: #7f8c8d; }
        """

    def _html_section(self, title: str, data: Any) -> str:
        """Generate HTML section."""
        if isinstance(data, dict):
            items = []
            for k, v in data.items():
                if isinstance(v, (int, float)):
                    items.append(f"""
                        <div class='metric'>
                            <div class='metric-value'>{v:.2f if isinstance(v, float) else v}</div>
                            <div class='metric-label'>{k}</div>
                        </div>
                    """)
                else:
                    items.append(f"<p><strong>{k}:</strong> {v}</p>")
            return f"<h2>{title}</h2><div>{''.join(items)}</div>"
        else:
            return f"<h2>{title}</h2><pre>{json.dumps(data, indent=2, default=str)}</pre>"

    def _html_table_section(self, title: str, data: List[Dict[str, Any]]) -> str:
        """Generate HTML table section."""
        if not data:
            return f"<h2>{title}</h2><p>No data available</p>"

        # Handle list of dicts or extract from results
        if isinstance(data, dict) and "results" in data:
            data = data["results"]
        if not isinstance(data, list):
            return self._html_section(title, data)

        columns = list(data[0].keys()) if data else []

        rows = []
        for item in data[:100]:  # Limit rows
            cells = []
            for col in columns:
                val = item.get(col, "")
                if isinstance(val, float):
                    val = f"{val:.4f}"
                elif isinstance(val, (dict, list)):
                    val = json.dumps(val, default=str)[:50]
                cells.append(f"<td>{val}</td>")
            rows.append(f"<tr>{''.join(cells)}</tr>")

        headers = "".join(f"<th>{col}</th>" for col in columns)

        return f"""
            <h2>{title}</h2>
            <table>
                <thead><tr>{headers}</tr></thead>
                <tbody>{''.join(rows)}</tbody>
            </table>
        """

    def _html_insights_section(self, title: str, insights: List[Dict[str, Any]]) -> str:
        """Generate HTML insights section."""
        if not insights:
            return f"<h2>{title}</h2><p>No insights generated</p>"

        items = []
        for insight in insights:
            severity = insight.get("severity", "info")
            items.append(f"""
                <div class='insight insight-{severity}'>
                    <h3>{insight.get('title', 'Insight')}</h3>
                    <p>{insight.get('description', '')}</p>
                </div>
            """)

        return f"<h2>{title}</h2>{''.join(items)}"


def export_results(
    results: Dict[str, Any],
    output_path: Union[str, Path],
    format: str = "json",
) -> Path:
    """
    Convenience function to export results.

    Args:
        results: Analysis results
        output_path: Output file path
        format: Export format

    Returns:
        Path to exported file
    """
    exporter = ResultExporter()
    return exporter.export(results, output_path, format)
