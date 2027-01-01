"""
Command handlers for the CLI.
"""

import sys
import json
import uuid
from pathlib import Path
from typing import Any, Optional
import pandas as pd

from .config import get_config
from .models.dataset import (
    Dataset,
    init_db,
    save_dataset,
    get_dataset,
    list_datasets,
    delete_dataset,
    save_analysis_result,
    get_cached_analysis,
    save_insight,
    get_insights,
    AnalysisResult,
    Insight,
)
from .ingestion import load_data, detect_schema, validate_data, DataLoaderFactory
from .ingestion.loaders import cache_df, get_cached_df
from .analysis import (
    StatisticalEngine,
    CorrelationEngine,
    AnomalyDetector,
    TimeSeriesAnalyzer,
    PatternEngine,
)
from .insights import generate_insights
from .output import OutputFormatter, ResultExporter
from .llm import parse_query, narrate_results
from .llm.query_parser import QueryExecutor


def _get_formatter(args) -> OutputFormatter:
    """Get output formatter based on args."""
    return OutputFormatter()


def _load_dataset_df(name: str) -> tuple[Optional[Dataset], Optional[pd.DataFrame]]:
    """Load dataset metadata and DataFrame."""
    dataset = get_dataset(name)
    if not dataset:
        return None, None

    # Try cache first
    df = get_cached_df(dataset.dataset_id)
    if df is not None:
        return dataset, df

    # Load from source
    try:
        df = load_data(dataset.source_path, dataset.source_type)
        cache_df(dataset.dataset_id, df)
        return dataset, df
    except Exception as e:
        print(f"Error loading data: {e}", file=sys.stderr)
        return dataset, None


def _output_results(results: Any, args, result_type: str = None) -> None:
    """Output results in the requested format."""
    formatter = _get_formatter(args)
    format_type = getattr(args, "format", "table")

    if format_type == "json":
        print(formatter.format_json(results))
    elif format_type == "csv":
        if isinstance(results, list):
            print(formatter.format_csv(results))
        elif isinstance(results, dict) and "results" in results:
            print(formatter.format_csv(results["results"]))
        else:
            print(formatter.format_json(results))
    else:
        from .output.formatter import format_results
        print(format_results(results, "table", result_type))


def cmd_load(args) -> None:
    """Load a dataset into the analyzer."""
    init_db()

    file_path = Path(args.file).resolve()
    if not file_path.exists():
        print(f"Error: File not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    name = args.name or file_path.stem
    source_type = args.type or DataLoaderFactory.detect_format(file_path)

    if not source_type:
        print(f"Error: Cannot detect file type. Supported: {DataLoaderFactory.get_supported_formats()}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {file_path}...")

    try:
        df = load_data(file_path, source_type)
    except Exception as e:
        print(f"Error loading file: {e}", file=sys.stderr)
        sys.exit(1)

    # Detect schema
    schema = detect_schema(df)

    # Validate data
    validation = validate_data(df)
    if validation.warnings > 0:
        print(f"Warning: {validation.warnings} data quality warnings found")
    if validation.errors > 0:
        print(f"Warning: {validation.errors} data quality errors found")

    # Create dataset record
    dataset_id = str(uuid.uuid4())[:8]
    dataset = Dataset(
        dataset_id=dataset_id,
        name=name,
        source_path=str(file_path),
        source_type=source_type,
        row_count=len(df),
        column_count=len(df.columns),
        schema_json=json.dumps([col.to_dict() for col in schema]),
    )

    # Save to database
    save_dataset(dataset)

    # Cache DataFrame
    cache_df(dataset_id, df)

    print(f"Loaded dataset '{name}':")
    print(f"  ID: {dataset_id}")
    print(f"  Rows: {len(df)}")
    print(f"  Columns: {len(df.columns)}")
    print(f"  Source: {file_path}")


def cmd_list(args) -> None:
    """List all loaded datasets."""
    init_db()

    datasets = list_datasets()
    if not datasets:
        print("No datasets loaded. Use 'load' command to add a dataset.")
        return

    formatter = _get_formatter(args)
    data = [
        {
            "name": d.name,
            "id": d.dataset_id,
            "rows": d.row_count,
            "columns": d.column_count,
            "type": d.source_type,
            "created": d.created_at.strftime("%Y-%m-%d %H:%M"),
        }
        for d in datasets
    ]

    print(formatter.format_table(data, "Loaded Datasets"))


def cmd_summary(args) -> None:
    """Show dataset summary."""
    init_db()

    dataset, df = _load_dataset_df(args.dataset)
    if dataset is None:
        print(f"Error: Dataset '{args.dataset}' not found", file=sys.stderr)
        sys.exit(1)
    if df is None:
        print(f"Error: Could not load data for '{args.dataset}'", file=sys.stderr)
        sys.exit(1)

    stats_engine = StatisticalEngine()
    summary = stats_engine.summary_statistics(df)

    # Add dataset info
    summary["name"] = dataset.name
    summary["dataset_id"] = dataset.dataset_id
    summary["source_path"] = dataset.source_path
    summary["source_type"] = dataset.source_type

    _output_results(summary, args, "summary")


def cmd_stats(args) -> None:
    """Show descriptive statistics."""
    init_db()

    dataset, df = _load_dataset_df(args.dataset)
    if dataset is None:
        print(f"Error: Dataset '{args.dataset}' not found", file=sys.stderr)
        sys.exit(1)
    if df is None:
        print(f"Error: Could not load data for '{args.dataset}'", file=sys.stderr)
        sys.exit(1)

    columns = args.columns if hasattr(args, "columns") and args.columns else None

    stats_engine = StatisticalEngine()
    stats = stats_engine.descriptive_stats(df, columns)

    results = [s.to_dict() for s in stats]
    _output_results({"results": results}, args, "statistics")


def cmd_correlate(args) -> None:
    """Show correlation analysis."""
    init_db()

    dataset, df = _load_dataset_df(args.dataset)
    if dataset is None:
        print(f"Error: Dataset '{args.dataset}' not found", file=sys.stderr)
        sys.exit(1)
    if df is None:
        print(f"Error: Could not load data for '{args.dataset}'", file=sys.stderr)
        sys.exit(1)

    threshold = getattr(args, "threshold", 0.5)

    corr_engine = CorrelationEngine()
    correlations = corr_engine.pairwise_correlations(df, threshold=threshold)

    results = [c.to_dict() for c in correlations]
    _output_results({"results": results}, args, "correlation")


def cmd_anomalies(args) -> None:
    """Detect anomalies/outliers."""
    init_db()

    dataset, df = _load_dataset_df(args.dataset)
    if dataset is None:
        print(f"Error: Dataset '{args.dataset}' not found", file=sys.stderr)
        sys.exit(1)
    if df is None:
        print(f"Error: Could not load data for '{args.dataset}'", file=sys.stderr)
        sys.exit(1)

    threshold = getattr(args, "threshold", 3.0)
    method = getattr(args, "method", "zscore")

    detector = AnomalyDetector()
    anomalies = detector.detect(df, method=method, threshold=threshold)
    summary = detector.summary(anomalies, df)

    results = {
        "anomalies": [a.to_dict() for a in anomalies[:100]],
        "summary": summary,
    }

    _output_results(results, args, "anomaly")


def cmd_trends(args) -> None:
    """Analyze time series trends."""
    init_db()

    dataset, df = _load_dataset_df(args.dataset)
    if dataset is None:
        print(f"Error: Dataset '{args.dataset}' not found", file=sys.stderr)
        sys.exit(1)
    if df is None:
        print(f"Error: Could not load data for '{args.dataset}'", file=sys.stderr)
        sys.exit(1)

    time_col = getattr(args, "time_col", None)
    value_col = getattr(args, "value_col", None)

    # Auto-detect time column if not specified
    if not time_col:
        from .ingestion.schema_detector import infer_time_column
        time_col = infer_time_column(df)
        if not time_col:
            print("Error: No time column found. Use --time-col to specify.", file=sys.stderr)
            sys.exit(1)

    # Auto-detect value column if not specified
    if not value_col:
        numeric_cols = df.select_dtypes(include=["number"]).columns
        if len(numeric_cols) == 0:
            print("Error: No numeric columns found. Use --value-col to specify.", file=sys.stderr)
            sys.exit(1)
        value_col = numeric_cols[0]

    analyzer = TimeSeriesAnalyzer()
    results = analyzer.analyze_trends(df, time_col, value_col)

    _output_results(results, args, "trend")


def cmd_patterns(args) -> None:
    """Discover patterns in data."""
    init_db()

    dataset, df = _load_dataset_df(args.dataset)
    if dataset is None:
        print(f"Error: Dataset '{args.dataset}' not found", file=sys.stderr)
        sys.exit(1)
    if df is None:
        print(f"Error: Could not load data for '{args.dataset}'", file=sys.stderr)
        sys.exit(1)

    engine = PatternEngine()

    results = {
        "entropy": engine.entropy_analysis(df),
        "relationships": engine.find_relationships(df),
    }

    # Clustering if requested
    if getattr(args, "cluster", False):
        n_clusters = getattr(args, "n_clusters", 5)
        results["clustering"] = engine.clustering(df, n_clusters=n_clusters)

    _output_results(results, args, "patterns")


def cmd_insights(args) -> None:
    """Auto-generate insights."""
    init_db()

    dataset, df = _load_dataset_df(args.dataset)
    if dataset is None:
        print(f"Error: Dataset '{args.dataset}' not found", file=sys.stderr)
        sys.exit(1)
    if df is None:
        print(f"Error: Could not load data for '{args.dataset}'", file=sys.stderr)
        sys.exit(1)

    print("Generating insights...")
    insights = generate_insights(df)

    # Save insights to database
    for insight in insights:
        db_insight = Insight(
            dataset_id=dataset.dataset_id,
            insight_type=insight.insight_type,
            title=insight.title,
            description=insight.description,
            severity=insight.severity,
            confidence=insight.confidence,
            details_json=json.dumps(insight.details, default=str),
        )
        save_insight(db_insight)

    results = [i.to_dict() for i in insights]

    # Export if requested
    export_path = getattr(args, "export", None)
    if export_path:
        exporter = ResultExporter()
        exporter.export({"insights": results}, export_path)
        print(f"Insights exported to: {export_path}")

    _output_results(results, args, "insights")


def cmd_ask(args) -> None:
    """Natural language query."""
    init_db()

    dataset, df = _load_dataset_df(args.dataset)
    if dataset is None:
        print(f"Error: Dataset '{args.dataset}' not found", file=sys.stderr)
        sys.exit(1)
    if df is None:
        print(f"Error: Could not load data for '{args.dataset}'", file=sys.stderr)
        sys.exit(1)

    query = args.query
    use_llm = not getattr(args, "no_llm", False)

    print(f"Query: {query}")
    print()

    # Parse query
    columns = df.columns.tolist()
    parsed = parse_query(query, columns, use_llm=use_llm)

    print(f"Intent: {parsed.intent} (confidence: {parsed.confidence:.2f})")
    if parsed.columns:
        print(f"Columns: {', '.join(parsed.columns)}")
    print()

    # Execute query
    executor = QueryExecutor()
    results = executor.execute(parsed, df)

    # Narrate results
    narrative = narrate_results(results, results.get("type", "summary"), use_llm=use_llm)
    print(narrative)
    print()

    # Show raw results if requested
    if getattr(args, "show_raw", False):
        _output_results(results, args)


def cmd_export(args) -> None:
    """Export analysis results."""
    init_db()

    dataset, df = _load_dataset_df(args.dataset)
    if dataset is None:
        print(f"Error: Dataset '{args.dataset}' not found", file=sys.stderr)
        sys.exit(1)
    if df is None:
        print(f"Error: Could not load data for '{args.dataset}'", file=sys.stderr)
        sys.exit(1)

    output_path = args.output
    format_type = getattr(args, "format", "json")

    # Collect all analysis results
    results = {
        "dataset": {
            "name": dataset.name,
            "id": dataset.dataset_id,
            "source": dataset.source_path,
            "rows": dataset.row_count,
            "columns": dataset.column_count,
        },
    }

    stats_engine = StatisticalEngine()
    corr_engine = CorrelationEngine()
    anomaly_detector = AnomalyDetector()

    # Summary
    results["summary"] = stats_engine.summary_statistics(df)

    # Statistics
    stats = stats_engine.descriptive_stats(df)
    results["statistics"] = [s.to_dict() for s in stats]

    # Correlations
    correlations = corr_engine.pairwise_correlations(df, threshold=0.3)
    results["correlations"] = [c.to_dict() for c in correlations]

    # Anomalies
    anomalies = anomaly_detector.detect(df)
    results["anomalies"] = {
        "items": [a.to_dict() for a in anomalies[:100]],
        "summary": anomaly_detector.summary(anomalies, df),
    }

    # Insights
    insights = generate_insights(df)
    results["insights"] = [i.to_dict() for i in insights]

    # Export
    exporter = ResultExporter()
    exported_path = exporter.export(results, output_path, format_type)

    print(f"Results exported to: {exported_path}")


def cmd_delete(args) -> None:
    """Delete a dataset."""
    init_db()

    name = args.dataset
    if delete_dataset(name):
        print(f"Dataset '{name}' deleted")
    else:
        print(f"Dataset '{name}' not found", file=sys.stderr)
        sys.exit(1)


def cmd_visualize(args) -> None:
    """Generate charts and plots."""
    init_db()

    dataset, df = _load_dataset_df(args.dataset)
    if dataset is None:
        print(f"Error: Dataset '{args.dataset}' not found", file=sys.stderr)
        sys.exit(1)
    if df is None:
        print(f"Error: Could not load data for '{args.dataset}'", file=sys.stderr)
        sys.exit(1)

    from .visualization import DashboardBuilder
    from .visualization.themes import get_theme

    theme = get_theme(getattr(args, "theme", "default"))
    builder = DashboardBuilder(theme)
    chart_type = getattr(args, "type", "dashboard")
    fmt = getattr(args, "format", "png")
    output = getattr(args, "output", None)
    columns = getattr(args, "columns", None)

    if chart_type == "dashboard":
        result = builder.auto_dashboard(df, output=output, fmt=fmt, title=f"{args.dataset} Dashboard")
    else:
        kwargs = {}
        if columns and chart_type in ("histogram", "box_plot", "violin_plot"):
            if chart_type == "histogram":
                kwargs["column"] = columns[0]
            else:
                kwargs["columns"] = columns
        elif chart_type == "correlation_heatmap" and columns:
            kwargs["columns"] = columns
        elif chart_type == "timeseries" and columns:
            if len(columns) >= 2:
                kwargs["time_column"] = columns[0]
                kwargs["value_column"] = columns[1]
            else:
                print("Error: timeseries requires --columns <time_col> <value_col>", file=sys.stderr)
                sys.exit(1)
        elif chart_type == "anomaly_scatter":
            detector = AnomalyDetector()
            anomalies = detector.detect(df)
            kwargs["anomalies"] = anomalies
        result = builder.chart_for_type(chart_type, df, output=output, fmt=fmt, **kwargs)

    if output:
        print(f"Chart saved to: {output}")
    elif isinstance(result, bytes):
        print(f"Chart generated ({len(result)} bytes). Use --output/-o to save to file.")
    else:
        print("Chart generated. Use --output/-o to save to file.")


def cmd_watch(args) -> None:
    """Watch a file for changes and re-analyze."""
    import asyncio
    from .streaming import FileWatcher, IncrementalAnalyzer

    file_path = Path(args.file).resolve()
    if not file_path.exists():
        print(f"Error: File not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    interval = getattr(args, "interval", 2.0)
    analyzer = IncrementalAnalyzer()

    async def on_change(path: str):
        try:
            from .ingestion import load_data
            df = load_data(path)
            results = analyzer.analyze(df)
            current = results["current"]
            print(f"\n[Analysis #{results['analysis_number']}] "
                  f"{current['row_count']} rows, "
                  f"{len(current['anomalies'])} anomalies, "
                  f"{len(current['insights'])} insights "
                  f"({current['analysis_time']:.2f}s)")
            if results["deltas"]:
                d = results["deltas"]
                if d["row_count_change"] != 0:
                    print(f"  Rows: {d['row_count_change']:+d}")
                if d["anomaly_count_change"] != 0:
                    print(f"  Anomalies: {d['anomaly_count_change']:+d}")
                if d["new_anomaly_columns"]:
                    print(f"  New anomaly columns: {', '.join(d['new_anomaly_columns'])}")
        except Exception as e:
            print(f"Error analyzing: {e}", file=sys.stderr)

    async def run():
        watcher = FileWatcher(str(file_path), interval=interval, on_change=on_change)
        # Run initial analysis
        await on_change(str(file_path))
        print(f"\nWatching {file_path} (interval={interval}s). Press Ctrl+C to stop.")
        await watcher.start()
        try:
            while True:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            await watcher.stop()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("\nStopped watching.")


def cmd_dashboard(args) -> None:
    """Launch live analysis dashboard."""
    file_path = Path(args.file).resolve()
    if not file_path.exists():
        print(f"Error: File not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 8090)
    watch_file = getattr(args, "watch", None)
    interval = getattr(args, "interval", 2.0)

    watch_path = str(watch_file.resolve()) if watch_file else str(file_path)

    try:
        from .streaming import create_analyzer_app
        import uvicorn
    except ImportError as e:
        print(f"Error: {e}. Install with: pip install fastapi uvicorn", file=sys.stderr)
        sys.exit(1)

    app = create_analyzer_app(
        file_path=str(file_path),
        watch=True,
        watch_interval=interval,
    )

    print(f"Starting dashboard at http://{host}:{port}")
    print(f"Watching: {watch_path}")
    print("Press Ctrl+C to stop.")

    uvicorn.run(app, host=host, port=port, log_level="warning")
