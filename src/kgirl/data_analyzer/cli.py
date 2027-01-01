#!/usr/bin/env python3
"""
kgirl-analyze: Offline data analysis CLI powered by local LLM

Usage:
    kgirl-analyze <command> [options]

Commands:
    load        Load a dataset
    list        List all loaded datasets
    summary     Dataset summary
    stats       Descriptive statistics
    correlate   Correlation analysis
    anomalies   Detect outliers
    trends      Time series trends
    patterns    Pattern discovery
    insights    Auto-generate insights
    ask         Natural language query
    export      Export analysis results
    delete      Delete a dataset
    visualize   Generate charts and plots
    watch       Watch a file for changes
    dashboard   Launch live analysis dashboard
"""

import argparse
import sys
from pathlib import Path


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser."""
    parser = argparse.ArgumentParser(
        prog="kgirl-analyze",
        description="Offline data analysis CLI powered by local LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Load and analyze CSV
    kgirl-analyze load sales_2024.csv --name sales
    kgirl-analyze summary sales
    kgirl-analyze stats sales

    # Natural language queries
    kgirl-analyze ask sales "what are the strongest correlations?"
    kgirl-analyze ask sales "show me anomalies in revenue"

    # Export results
    kgirl-analyze export sales --format json -o report.json
"""
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # load command
    load_parser = subparsers.add_parser("load", help="Load a dataset")
    load_parser.add_argument("file", type=Path, help="Path to data file")
    load_parser.add_argument("--name", "-n", help="Dataset name (default: filename)")
    load_parser.add_argument(
        "--type", "-t",
        choices=["csv", "json", "parquet", "xlsx", "sqlite"],
        help="File type (auto-detected if not specified)"
    )

    # list command
    subparsers.add_parser("list", help="List all loaded datasets")

    # delete command
    delete_parser = subparsers.add_parser("delete", help="Delete a dataset")
    delete_parser.add_argument("dataset", help="Dataset name")

    # summary command
    summary_parser = subparsers.add_parser("summary", help="Dataset summary")
    summary_parser.add_argument("dataset", help="Dataset name")
    summary_parser.add_argument(
        "--format", "-f",
        choices=["table", "json", "csv"],
        default="table",
        help="Output format"
    )

    # stats command
    stats_parser = subparsers.add_parser("stats", help="Descriptive statistics")
    stats_parser.add_argument("dataset", help="Dataset name")
    stats_parser.add_argument("--columns", "-c", nargs="+", help="Specific columns")
    stats_parser.add_argument(
        "--format", "-f",
        choices=["table", "json", "csv"],
        default="table",
        help="Output format"
    )

    # correlate command
    corr_parser = subparsers.add_parser("correlate", help="Correlation analysis")
    corr_parser.add_argument("dataset", help="Dataset name")
    corr_parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.5,
        help="Min correlation to show (default: 0.5)"
    )
    corr_parser.add_argument(
        "--format", "-f",
        choices=["table", "json", "csv"],
        default="table",
        help="Output format"
    )

    # anomalies command
    anom_parser = subparsers.add_parser("anomalies", help="Detect outliers")
    anom_parser.add_argument("dataset", help="Dataset name")
    anom_parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=3.0,
        help="Z-score threshold (default: 3.0)"
    )
    anom_parser.add_argument(
        "--method", "-m",
        choices=["zscore", "iqr", "isolation", "mad"],
        default="zscore",
        help="Detection method"
    )
    anom_parser.add_argument(
        "--format", "-f",
        choices=["table", "json", "csv"],
        default="table",
        help="Output format"
    )

    # trends command
    trends_parser = subparsers.add_parser("trends", help="Time series trends")
    trends_parser.add_argument("dataset", help="Dataset name")
    trends_parser.add_argument("--time-col", help="Time column name")
    trends_parser.add_argument("--value-col", help="Value column name")
    trends_parser.add_argument(
        "--format", "-f",
        choices=["table", "json", "csv"],
        default="table",
        help="Output format"
    )

    # patterns command
    patterns_parser = subparsers.add_parser("patterns", help="Pattern discovery")
    patterns_parser.add_argument("dataset", help="Dataset name")
    patterns_parser.add_argument("--cluster", action="store_true", help="Include clustering")
    patterns_parser.add_argument("--n-clusters", type=int, default=5, help="Number of clusters")
    patterns_parser.add_argument(
        "--format", "-f",
        choices=["table", "json", "csv"],
        default="json",
        help="Output format"
    )

    # insights command
    insights_parser = subparsers.add_parser("insights", help="Auto-generate insights")
    insights_parser.add_argument("dataset", help="Dataset name")
    insights_parser.add_argument("--export", "-e", type=Path, help="Export to file")
    insights_parser.add_argument(
        "--format", "-f",
        choices=["table", "json"],
        default="table",
        help="Output format"
    )

    # ask command (NL queries)
    ask_parser = subparsers.add_parser("ask", help="Natural language query")
    ask_parser.add_argument("dataset", help="Dataset name")
    ask_parser.add_argument("query", help="Your question in natural language")
    ask_parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Use rule-based parsing only (no LLM)"
    )
    ask_parser.add_argument(
        "--show-raw",
        action="store_true",
        help="Show raw results in addition to narrative"
    )

    # export command
    export_parser = subparsers.add_parser("export", help="Export analysis results")
    export_parser.add_argument("dataset", help="Dataset name")
    export_parser.add_argument("--output", "-o", type=Path, required=True, help="Output file")
    export_parser.add_argument(
        "--format", "-f",
        choices=["json", "csv", "html"],
        default="json",
        help="Export format"
    )

    # visualize command
    viz_parser = subparsers.add_parser("visualize", help="Generate charts and plots")
    viz_parser.add_argument("dataset", help="Dataset name")
    viz_parser.add_argument(
        "--type", "-t",
        choices=[
            "histogram", "box_plot", "violin_plot", "correlation_heatmap",
            "anomaly_scatter", "timeseries", "cluster_scatter", "dashboard",
        ],
        default="dashboard",
        help="Chart type (default: dashboard)"
    )
    viz_parser.add_argument("--columns", "-c", nargs="+", help="Columns to visualize")
    viz_parser.add_argument("--output", "-o", type=Path, help="Output file")
    viz_parser.add_argument(
        "--format", "-f",
        choices=["png", "svg", "html"],
        default="png",
        help="Output format (default: png)"
    )
    viz_parser.add_argument("--theme", choices=["default", "dark"], default="default", help="Chart theme")

    # watch command
    watch_parser = subparsers.add_parser("watch", help="Watch a file for changes")
    watch_parser.add_argument("file", type=Path, help="File to watch")
    watch_parser.add_argument(
        "--interval", "-i",
        type=float,
        default=2.0,
        help="Polling interval in seconds (default: 2)"
    )

    # dashboard command
    dash_parser = subparsers.add_parser("dashboard", help="Launch live analysis dashboard")
    dash_parser.add_argument("file", type=Path, help="Data file to analyze")
    dash_parser.add_argument("--port", "-p", type=int, default=8090, help="Server port (default: 8090)")
    dash_parser.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1)")
    dash_parser.add_argument("--watch", "-w", type=Path, help="Watch this file for changes")
    dash_parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="File watch interval in seconds (default: 2)"
    )

    return parser


def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    # Import commands module
    from . import commands

    # Get handler function
    handler_name = f"cmd_{args.command.replace('-', '_')}"
    handler = getattr(commands, handler_name, None)

    if handler is None:
        print(f"Error: Unknown command '{args.command}'", file=sys.stderr)
        sys.exit(1)

    try:
        handler(args)
    except KeyboardInterrupt:
        print("\nInterrupted")
        sys.exit(130)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
